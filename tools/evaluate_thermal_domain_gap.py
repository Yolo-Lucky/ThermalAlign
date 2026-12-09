#!/usr/bin/env python3
"""Quantify the gap between real and synthetic thermal image domains.

The tool extracts frozen ResNet or DINOv2 features, trains a linear domain
discriminator, and reports held-out AUROC, Proxy A-distance, Fréchet distance,
polynomial-kernel MMD and CORAL. In paired mode, real and synthetic views of
the same scene are kept in the same split to prevent content leakage.

High discriminator AUROC means that the two domains remain separable.  AUROC
near 0.5 is evidence of domain confusion under this representation, but is not
proof of radiometric or physical thermal fidelity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: str
    label: int  # 0: real, 1: synthetic
    group: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a real-vs-synthetic thermal domain discriminator and measure feature distance."
    )
    parser.add_argument("--real-root", type=Path, required=True)
    parser.add_argument("--synthetic-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--paired-by-stem",
        action="store_true",
        help=(
            "Match real and synthetic files by stem and keep each pair in one split. "
            "Recommended when synthetic images were generated from paired RGB scenes."
        ),
    )
    parser.add_argument(
        "--pair-key",
        choices=("relative", "basename"),
        default="relative",
        help="Key used by --paired-by-stem (default: relative path without extension).",
    )
    parser.add_argument(
        "--input-mode",
        choices=("grayscale", "rgb"),
        default="grayscale",
        help=(
            "grayscale avoids trivial discrimination from palette color and is recommended "
            "for the main thermal-domain result."
        ),
    )
    parser.add_argument(
        "--max-samples-per-domain",
        type=int,
        default=10000,
        help="Maximum number of real images and synthetic images (default: 10000 each).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:0."
    )
    parser.add_argument(
        "--backbone",
        choices=("resnet18", "resnet50", "dinov2_vitb14"),
        default="resnet50",
        help=(
            "Frozen feature encoder used by the linear domain discriminator "
            "(default: resnet50)."
        ),
    )
    parser.add_argument(
        "--backbone-weights",
        choices=("imagenet", "none"),
        default="imagenet",
        help="Use official pretrained weights or random weights (random is for smoke tests only).",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Optional local backbone state_dict; overrides --backbone-weights.",
    )
    parser.add_argument(
        "--dinov2-repo",
        type=Path,
        default=None,
        help=(
            "Optional local facebookresearch/dinov2 checkout for --backbone "
            "dinov2_vitb14. Without it, torch.hub uses the remote repository."
        ),
    )
    parser.add_argument(
        "--feature-normalization",
        choices=("none", "l2"),
        default="l2",
        help="Normalize frozen features before all domain metrics (default: l2).",
    )
    parser.add_argument(
        "--distance-dim",
        type=int,
        default=256,
        help=(
            "PCA dimension used for Fréchet/MMD/CORAL distances. PCA is fitted "
            "only on the training split (default: 256)."
        ),
    )
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--mmd-repeats", type=int, default=50)
    parser.add_argument("--mmd-subset-size", type=int, default=500)
    args = parser.parse_args()

    if args.max_samples_per_domain < 10:
        parser.error("--max-samples-per-domain must be at least 10")
    if not (0.0 < args.test_ratio < 1.0):
        parser.error("--test-ratio must be in (0, 1)")
    if not (0.0 < args.val_ratio < 1.0 - args.test_ratio):
        parser.error("--val-ratio must be in (0, 1 - test_ratio)")
    if args.batch_size <= 0 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers must be non-negative")
    if args.bootstrap_repeats < 0 or args.mmd_repeats <= 0 or args.mmd_subset_size < 2:
        parser.error("invalid bootstrap/MMD settings")
    if args.distance_dim < 2:
        parser.error("--distance-dim must be at least 2")
    return args


def discover_images(root: Path) -> list[Path]:
    images = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.as_posix(),
    )
    if not images:
        raise ValueError(f"No supported images found under {root}")
    return images


def pair_key(path: Path, root: Path, mode: str) -> str:
    if mode == "basename":
        return path.stem
    return path.relative_to(root).with_suffix("").as_posix()


def unique_path_map(paths: Sequence[Path], root: Path, mode: str) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in paths:
        key = pair_key(path, root, mode)
        if key in mapping:
            duplicates.append(key)
        else:
            mapping[key] = path
    if duplicates:
        raise ValueError(
            f"Pair key is not unique under {root}; examples: {', '.join(duplicates[:5])}. "
            "Use --pair-key relative or remove duplicate names."
        )
    return mapping


def build_samples(args: argparse.Namespace) -> tuple[list[Sample], dict[str, int]]:
    real_paths = discover_images(args.real_root)
    synthetic_paths = discover_images(args.synthetic_root)
    real_discovered = len(real_paths)
    synthetic_discovered = len(synthetic_paths)
    rng = random.Random(args.seed)

    if args.paired_by_stem:
        real_map = unique_path_map(real_paths, args.real_root, args.pair_key)
        synthetic_map = unique_path_map(synthetic_paths, args.synthetic_root, args.pair_key)
        common_keys = sorted(real_map.keys() & synthetic_map.keys())
        if len(common_keys) < 10:
            raise ValueError(
                f"Only {len(common_keys)} matched pairs found. Check --pair-key and directory layout."
            )
        rng.shuffle(common_keys)
        common_keys = common_keys[: args.max_samples_per_domain]
        samples = []
        for key in common_keys:
            samples.append(Sample(str(real_map[key]), 0, key))
            samples.append(Sample(str(synthetic_map[key]), 1, key))
        pairing = {
            "real_discovered": real_discovered,
            "synthetic_discovered": synthetic_discovered,
            "matched_pairs_used": len(common_keys),
            "unmatched_real": len(real_map.keys() - synthetic_map.keys()),
            "unmatched_synthetic": len(synthetic_map.keys() - real_map.keys()),
        }
    else:
        domain_count = min(len(real_paths), len(synthetic_paths), args.max_samples_per_domain)
        if domain_count < 10:
            raise ValueError("At least 10 images per domain are required")
        real_paths = rng.sample(real_paths, domain_count)
        synthetic_paths = rng.sample(synthetic_paths, domain_count)
        samples = [Sample(str(path), 0, f"real::{path}") for path in real_paths]
        samples += [Sample(str(path), 1, f"synthetic::{path}") for path in synthetic_paths]
        pairing = {
            "real_discovered": real_discovered,
            "synthetic_discovered": synthetic_discovered,
            "balanced_samples_per_domain": domain_count,
        }
    return samples, pairing


def split_indices(
    samples: Sequence[Sample], paired: bool, test_ratio: float, val_ratio: float, seed: int
) -> dict[str, np.ndarray]:
    indices = np.arange(len(samples))
    labels = np.asarray([sample.label for sample in samples])
    groups = np.asarray([sample.group for sample in samples])

    if paired:
        first_split = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        train_val_idx, test_idx = next(first_split.split(indices, labels, groups))
        relative_val_ratio = val_ratio / (1.0 - test_ratio)
        second_split = GroupShuffleSplit(
            n_splits=1, test_size=relative_val_ratio, random_state=seed + 1
        )
        relative_train, relative_val = next(
            second_split.split(
                train_val_idx, labels[train_val_idx], groups[train_val_idx]
            )
        )
        train_idx = train_val_idx[relative_train]
        val_idx = train_val_idx[relative_val]
    else:
        train_val_idx, test_idx = train_test_split(
            indices, test_size=test_ratio, random_state=seed, stratify=labels
        )
        relative_val_ratio = val_ratio / (1.0 - test_ratio)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=relative_val_ratio,
            random_state=seed + 1,
            stratify=labels[train_val_idx],
        )

    result = {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}
    for name, split_idx in result.items():
        split_labels = labels[split_idx]
        if len(np.unique(split_labels)) != 2:
            raise ValueError(f"{name} split does not contain both domains")
    return result


def load_thermal_image(path: str, mode: str) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        if mode == "rgb":
            return image.convert("RGB")
        array = np.asarray(image)
        if array.ndim == 3:
            # Convert RGB/pseudocolor to luminance without retaining palette color.
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
            array = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        else:
            array = array.astype(np.float32)
        finite = np.isfinite(array)
        if not finite.any():
            raise ValueError(f"Image contains no finite pixels: {path}")
        low, high = np.percentile(array[finite], (1.0, 99.0))
        if high - low < 1e-8:
            normalized = np.zeros(array.shape, dtype=np.uint8)
        else:
            normalized = np.uint8(np.clip((array - low) / (high - low), 0.0, 1.0) * 255.0)
        return Image.fromarray(normalized, mode="L").convert("RGB")


class ThermalDomainDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], input_mode: str):
        self.samples = samples
        self.input_mode = input_mode
        self.transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = self.transform(load_thermal_image(sample.path, self.input_mode))
        return image, sample.label, index


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "teacher", "student"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("Backbone checkpoint does not contain a state_dict mapping")
    cleaned = {}
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        key = str(key)
        changed = True
        while changed:
            changed = False
            for prefix in (
                "module.",
                "model.",
                "teacher.",
                "student.",
                "backbone.",
                "encoder.",
            ):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        cleaned[key] = value
    return cleaned


def build_backbone(
    args: argparse.Namespace, device: torch.device
) -> tuple[nn.Module, int, str]:
    if args.backbone in {"resnet18", "resnet50"}:
        if args.backbone == "resnet18":
            constructor = models.resnet18
            weights_enum = models.ResNet18_Weights.IMAGENET1K_V1
            feature_dim = 512
        else:
            constructor = models.resnet50
            weights_enum = models.ResNet50_Weights.IMAGENET1K_V2
            feature_dim = 2048

        if args.weights_path is not None:
            model = constructor(weights=None)
            checkpoint = torch.load(args.weights_path, map_location="cpu")
            model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
            weight_source = str(args.weights_path)
        elif args.backbone_weights == "imagenet":
            try:
                model = constructor(weights=weights_enum)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load official weights for {args.backbone}. Provide a "
                    "cached/downloadable weight or pass --weights-path."
                ) from exc
            weight_source = str(weights_enum)
        else:
            model = constructor(weights=None)
            weight_source = "random"
        model.fc = nn.Identity()
    else:
        source = "local" if args.dinov2_repo is not None else "github"
        repo = (
            str(args.dinov2_repo)
            if args.dinov2_repo is not None
            else "facebookresearch/dinov2"
        )
        use_official_weights = args.weights_path is None and args.backbone_weights == "imagenet"
        try:
            model = torch.hub.load(
                repo,
                "dinov2_vitb14",
                source=source,
                pretrained=use_official_weights,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not construct DINOv2 ViT-B/14. On an offline cluster, clone "
                "facebookresearch/dinov2 and pass --dinov2-repo plus --weights-path."
            ) from exc
        if args.weights_path is not None:
            checkpoint = torch.load(args.weights_path, map_location="cpu")
            model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
            weight_source = str(args.weights_path)
        else:
            weight_source = "official_dinov2" if use_official_weights else "random"
        feature_dim = int(getattr(model, "embed_dim", 768))

    model.eval().requires_grad_(False)
    return model.to(device), feature_dim, weight_source


def extract_features(
    samples: Sequence[Sample], args: argparse.Namespace, device: torch.device
) -> tuple[np.ndarray, dict[str, str | int]]:
    dataset = ThermalDomainDataset(samples, args.input_mode)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=args.workers > 0,
    )
    model, feature_dim, weight_source = build_backbone(args, device)
    features = np.empty((len(samples), feature_dim), dtype=np.float32)
    seen = 0
    with torch.inference_mode():
        for images, _, indices in loader:
            batch_features = model(images.to(device, non_blocking=False))
            if isinstance(batch_features, dict):
                for key in ("x_norm_clstoken", "features", "last_hidden_state"):
                    if key in batch_features:
                        batch_features = batch_features[key]
                        break
            if isinstance(batch_features, (tuple, list)):
                batch_features = batch_features[0]
            if batch_features.ndim == 3:
                batch_features = batch_features[:, 0]
            if batch_features.ndim != 2:
                raise ValueError(
                    f"Backbone must return [B,D] features, got {tuple(batch_features.shape)}"
                )
            batch_features = batch_features.float().cpu().numpy()
            features[indices.numpy()] = batch_features
            seen += len(indices)
            if seen % max(args.batch_size * 20, 1) == 0 or seen == len(samples):
                print(f"Extracted features: {seen}/{len(samples)}", flush=True)
    if args.feature_normalization == "l2":
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-12)
    return features, {
        "name": args.backbone,
        "feature_dim": feature_dim,
        "weights": weight_source,
        "normalization": args.feature_normalization,
    }


def _domain_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predictions = (scores >= 0.5).astype(np.int64)
    auc = float(roc_auc_score(labels, scores))
    accuracy = float(accuracy_score(labels, predictions))
    balanced_accuracy = float(balanced_accuracy_score(labels, predictions))
    # A classifier with labels accidentally reversed still demonstrates separability.
    separability_balanced_accuracy = max(balanced_accuracy, 1.0 - balanced_accuracy)
    proxy_a_distance = float(
        np.clip(4.0 * separability_balanced_accuracy - 2.0, 0.0, 2.0)
    )
    return {
        "auroc": auc,
        "separability_auroc": max(auc, 1.0 - auc),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "proxy_a_distance": proxy_a_distance,
    }


def bootstrap_domain_metrics(
    labels: np.ndarray, scores: np.ndarray, repeats: int, seed: int
) -> dict[str, list[float]] | None:
    if repeats == 0:
        return None
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "auroc": [],
        "balanced_accuracy": [],
        "proxy_a_distance": [],
    }
    for _ in range(repeats):
        chosen = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[chosen])) == 2:
            metrics = _domain_metrics(labels[chosen], scores[chosen])
            for key in values:
                values[key].append(metrics[key])
    if not values["auroc"]:
        return None
    return {
        key: [
            float(np.percentile(metric_values, 2.5)),
            float(np.percentile(metric_values, 97.5)),
        ]
        for key, metric_values in values.items()
    }


def train_discriminator(
    features: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
    seed: int,
    bootstrap_repeats: int,
):
    best_c = None
    best_val_auc = -math.inf
    for c_value in (0.01, 0.1, 1.0, 10.0):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
        classifier.fit(features[splits["train"]], labels[splits["train"]])
        val_scores = classifier.predict_proba(features[splits["val"]])[:, 1]
        val_auc = roc_auc_score(labels[splits["val"]], val_scores)
        if val_auc > best_val_auc:
            best_val_auc = float(val_auc)
            best_c = c_value

    fit_indices = np.concatenate([splits["train"], splits["val"]])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=best_c,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        ),
    )
    classifier.fit(features[fit_indices], labels[fit_indices])
    test_indices = splits["test"]
    test_scores = classifier.predict_proba(features[test_indices])[:, 1]
    test_labels = labels[test_indices]
    test_metrics = _domain_metrics(test_labels, test_scores)
    bootstrap = bootstrap_domain_metrics(
        test_labels, test_scores, bootstrap_repeats, seed + 2
    )
    metrics = {
        "selected_C": best_c,
        "validation_auroc": best_val_auc,
        "test_auroc": test_metrics["auroc"],
        "test_separability_auroc": test_metrics["separability_auroc"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_proxy_a_distance": test_metrics["proxy_a_distance"],
        "bootstrap_95ci": bootstrap,
    }
    return metrics, test_scores


def frechet_feature_distance(real: np.ndarray, synthetic: np.ndarray) -> float:
    real_mean, synthetic_mean = real.mean(axis=0), synthetic.mean(axis=0)
    real_cov = np.cov(real, rowvar=False)
    synthetic_cov = np.cov(synthetic, rowvar=False)
    covariance_mean, _ = linalg.sqrtm(real_cov @ synthetic_cov, disp=False)
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(real_cov.shape[0]) * 1e-6
        covariance_mean, _ = linalg.sqrtm(
            (real_cov + offset) @ (synthetic_cov + offset), disp=False
        )
    if np.iscomplexobj(covariance_mean):
        if not np.allclose(covariance_mean.imag, 0.0, atol=1e-3):
            raise ValueError("Fréchet covariance square root has a large imaginary component")
        covariance_mean = covariance_mean.real
    mean_difference = real_mean - synthetic_mean
    value = mean_difference @ mean_difference + np.trace(
        real_cov + synthetic_cov - 2.0 * covariance_mean
    )
    if not np.isfinite(value):
        raise ValueError("Fréchet feature distance is non-finite")
    return float(max(value, 0.0))


def polynomial_mmd_unbiased(x: np.ndarray, y: np.ndarray) -> float:
    dimension = x.shape[1]
    kernel_xx = (x @ x.T / dimension + 1.0) ** 3
    kernel_yy = (y @ y.T / dimension + 1.0) ** 3
    kernel_xy = (x @ y.T / dimension + 1.0) ** 3
    n, m = len(x), len(y)
    xx = (kernel_xx.sum() - np.trace(kernel_xx)) / (n * (n - 1))
    yy = (kernel_yy.sum() - np.trace(kernel_yy)) / (m * (m - 1))
    return float(xx + yy - 2.0 * kernel_xy.mean())


def coral_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Deep CORAL covariance discrepancy, normalized by feature dimension."""
    if len(x) < 2 or len(y) < 2:
        raise ValueError("CORAL requires at least two samples per domain")
    covariance_x = np.cov(x, rowvar=False)
    covariance_y = np.cov(y, rowvar=False)
    dimension = x.shape[1]
    difference = covariance_x - covariance_y
    return float(np.sum(difference * difference) / (4.0 * dimension * dimension))


def centroid_cosine_distance(x: np.ndarray, y: np.ndarray) -> float:
    centroid_x = x.mean(axis=0)
    centroid_y = y.mean(axis=0)
    denominator = np.linalg.norm(centroid_x) * np.linalg.norm(centroid_y)
    if denominator <= 1e-12:
        return float("nan")
    return float(1.0 - np.dot(centroid_x, centroid_y) / denominator)


def repeated_polynomial_mmd(
    real: np.ndarray, synthetic: np.ndarray, subset_size: int, repeats: int, seed: int
) -> tuple[float, float, int]:
    subset_size = min(subset_size, len(real), len(synthetic))
    if subset_size < 2:
        raise ValueError("MMD requires at least two test images per domain")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        real_subset = real[rng.choice(len(real), subset_size, replace=False)]
        synthetic_subset = synthetic[
            rng.choice(len(synthetic), subset_size, replace=False)
        ]
        values.append(polynomial_mmd_unbiased(real_subset, synthetic_subset))
    std = np.std(values, ddof=1 if len(values) > 1 else 0)
    return float(np.mean(values)), float(std), subset_size


def measure_feature_distance(
    first: np.ndarray,
    second: np.ndarray,
    subset_size: int,
    repeats: int,
    seed: int,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    count = min(len(first), len(second))
    if count < 2:
        raise ValueError("Feature distance requires at least two images in each set")
    first_equal = first[rng.choice(len(first), count, replace=False)]
    second_equal = second[rng.choice(len(second), count, replace=False)]
    mmd_mean, mmd_std, actual_subset = repeated_polynomial_mmd(
        first_equal, second_equal, subset_size, repeats, seed + 1
    )
    return {
        "sample_count_per_set": count,
        "frechet_feature_distance": frechet_feature_distance(first_equal, second_equal),
        "coral_distance": coral_distance(first_equal, second_equal),
        "centroid_cosine_distance": centroid_cosine_distance(first_equal, second_equal),
        "polynomial_mmd_mean": mmd_mean,
        "polynomial_mmd_std": mmd_std,
        "mmd_subset_size": actual_subset,
        "mmd_repeats": repeats,
    }


def main() -> int:
    args = parse_args()
    args.real_root = args.real_root.resolve()
    args.synthetic_root = args.synthetic_root.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.weights_path is not None:
        args.weights_path = args.weights_path.resolve()
    if args.dinov2_repo is not None:
        args.dinov2_repo = args.dinov2_repo.resolve()
    for root in (args.real_root, args.synthetic_root):
        if not root.is_dir():
            raise FileNotFoundError(f"Input directory not found: {root}")
    if args.weights_path is not None and not args.weights_path.is_file():
        raise FileNotFoundError(f"Backbone weights not found: {args.weights_path}")
    if args.dinov2_repo is not None and not args.dinov2_repo.is_dir():
        raise FileNotFoundError(f"DINOv2 repository not found: {args.dinov2_repo}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    samples, pairing_summary = build_samples(args)
    splits = split_indices(
        samples, args.paired_by_stem, args.test_ratio, args.val_ratio, args.seed
    )
    labels = np.asarray([sample.label for sample in samples], dtype=np.int64)
    print(f"Real root       : {args.real_root}")
    print(f"Synthetic root  : {args.synthetic_root}")
    print(f"Paired split    : {args.paired_by_stem}")
    print(f"Input mode      : {args.input_mode}")
    print(f"Backbone        : {args.backbone}")
    print(
        f"Samples         : {len(samples)} "
        f"({int((labels == 0).sum())} real, {int((labels == 1).sum())} synthetic)"
    )
    print(f"Device          : {device}")
    for name, indices in splits.items():
        print(f"{name:16}: {len(indices)}")

    features, backbone_info = extract_features(samples, args, device)
    discriminator_metrics, test_scores = train_discriminator(
        features, labels, splits, args.seed, args.bootstrap_repeats
    )

    # Fit the distance projection on training data only. This keeps ResNet50/DINOv2
    # covariance square roots tractable and avoids using test labels to define PCA.
    distance_dim = min(
        args.distance_dim,
        features.shape[1],
        max(2, len(splits["train"]) - 1),
    )
    if distance_dim < features.shape[1]:
        pca = PCA(n_components=distance_dim, svd_solver="randomized", random_state=args.seed)
        pca.fit(features[splits["train"]])
        distance_features = pca.transform(features).astype(np.float32)
        pca_explained_variance = float(pca.explained_variance_ratio_.sum())
    else:
        distance_features = features
        pca_explained_variance = 1.0

    test_indices = splits["test"]
    test_labels = labels[test_indices]
    test_features = distance_features[test_indices]
    real_features = test_features[test_labels == 0]
    synthetic_features = test_features[test_labels == 1]
    train_indices = splits["train"]
    train_labels = labels[train_indices]
    train_features = distance_features[train_indices]
    train_real_features = train_features[train_labels == 0]
    train_synthetic_features = train_features[train_labels == 1]
    feature_distances = {
        "cross_domain_real_test_vs_synthetic_test": measure_feature_distance(
            real_features,
            synthetic_features,
            args.mmd_subset_size,
            args.mmd_repeats,
            args.seed + 3,
        ),
        "within_real_train_vs_test": measure_feature_distance(
            train_real_features,
            real_features,
            args.mmd_subset_size,
            args.mmd_repeats,
            args.seed + 4,
        ),
        "within_synthetic_train_vs_test": measure_feature_distance(
            train_synthetic_features,
            synthetic_features,
            args.mmd_subset_size,
            args.mmd_repeats,
            args.seed + 5,
        ),
    }

    report = {
        "warning": (
            "Domain similarity is not proof of physical temperature or radiometric fidelity. "
            "Unpaired results may include scene/dataset bias."
        ),
        "real_root": str(args.real_root),
        "synthetic_root": str(args.synthetic_root),
        "paired_by_stem": args.paired_by_stem,
        "pair_key": args.pair_key if args.paired_by_stem else None,
        "input_mode": args.input_mode,
        "backbone": backbone_info,
        "distance_projection": {
            "dimension": int(distance_dim),
            "train_fitted_pca": bool(distance_dim < features.shape[1]),
            "explained_variance_ratio": pca_explained_variance,
        },
        "seed": args.seed,
        "pairing": pairing_summary,
        "split_counts": {name: len(indices) for name, indices in splits.items()},
        "discriminator": discriminator_metrics,
        "feature_distance": feature_distances,
        "interpretation": {
            "discriminator": (
                "AUROC near 0.5 indicates low separability; values approaching 1.0 indicate "
                "a readily detectable real/synthetic domain gap."
            ),
            "distance": (
                "Fréchet, CORAL and MMD distances are comparative: lower is closer only "
                "under the same backbone, PCA and preprocessing setup. Compare the "
                "cross-domain value against both within-domain train/test reference values."
            ),
            "proxy_a_distance": (
                "Proxy A-distance is in [0,2]: 0 means chance-level domain separation; "
                "2 means perfect separation by the selected frozen-feature linear probe."
            ),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "thermal_domain_gap_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    score_path = args.output_dir / "thermal_domain_discriminator_test_scores.csv"
    with score_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("path", "domain", "synthetic_probability", "group")
        )
        writer.writeheader()
        for sample_index, score in zip(test_indices, test_scores):
            sample = samples[int(sample_index)]
            writer.writerow(
                {
                    "path": sample.path,
                    "domain": "synthetic" if sample.label else "real",
                    "synthetic_probability": f"{float(score):.8f}",
                    "group": sample.group,
                }
            )

    cross_distance = feature_distances["cross_domain_real_test_vs_synthetic_test"]
    summary_path = args.output_dir / "thermal_domain_gap_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = (
            "real_root",
            "synthetic_root",
            "input_mode",
            "backbone",
            "test_auroc",
            "test_balanced_accuracy",
            "proxy_a_distance",
            "frechet_feature_distance",
            "polynomial_mmd_mean",
            "coral_distance",
            "centroid_cosine_distance",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "real_root": str(args.real_root),
                "synthetic_root": str(args.synthetic_root),
                "input_mode": args.input_mode,
                "backbone": args.backbone,
                "test_auroc": discriminator_metrics["test_auroc"],
                "test_balanced_accuracy": discriminator_metrics[
                    "test_balanced_accuracy"
                ],
                "proxy_a_distance": discriminator_metrics[
                    "test_proxy_a_distance"
                ],
                "frechet_feature_distance": cross_distance[
                    "frechet_feature_distance"
                ],
                "polynomial_mmd_mean": cross_distance["polynomial_mmd_mean"],
                "coral_distance": cross_distance["coral_distance"],
                "centroid_cosine_distance": cross_distance[
                    "centroid_cosine_distance"
                ],
            }
        )

    print(json.dumps(report["discriminator"], indent=2))
    print(json.dumps(report["feature_distance"], indent=2))
    print(f"Report: {report_path}")
    print(f"Scores: {score_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
