#!/usr/bin/env python3
"""Content-suppressed real/synthetic thermal artifact discrimination.

Unlike a full-image ImageNet/DINO domain classifier, this evaluator does not
use semantic embeddings.  It converts every image to normalized grayscale,
samples deterministic local patches, removes their low-frequency structure,
and measures residual/noise spectra, gradients, fixed-pattern row/column noise,
quantization and block artifacts.  Patch descriptors are aggregated per image,
so train/validation/test splitting is always performed at image level.

At least two independent real thermal domains are strongly recommended.  The
real-vs-real classifiers form a natural cross-sensor/cross-dataset reference;
real-vs-synthetic separability should be interpreted relative to that baseline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Domain:
    name: str
    path: Path
    kind: str  # real or synthetic


def parse_domain_spec(value: str, kind: str) -> Domain:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            f"{kind} domain must be NAME=/path, got {value!r}"
        )
    name, raw_path = value.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not name or not raw_path:
        raise argparse.ArgumentTypeError(
            f"{kind} domain must contain a non-empty name and path"
        )
    return Domain(name=name, path=Path(raw_path), kind=kind)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discriminate real and synthetic thermal appearance using local, "
            "content-suppressed sensor/artifact features."
        )
    )
    parser.add_argument(
        "--real-domain",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Real thermal domain; repeat for multiple datasets/sensors.",
    )
    parser.add_argument(
        "--synthetic-domain",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Synthetic thermal domain; repeat to compare generator variants.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images-per-domain", type=int, default=5000)
    parser.add_argument("--analysis-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args()

    args.real_domains = [parse_domain_spec(value, "real") for value in args.real_domain]
    args.synthetic_domains = [
        parse_domain_spec(value, "synthetic") for value in args.synthetic_domain
    ]
    names = [domain.name for domain in args.real_domains + args.synthetic_domains]
    if len(names) != len(set(names)):
        parser.error("Every domain NAME must be unique")
    if args.max_images_per_domain < 20:
        parser.error("--max-images-per-domain must be at least 20")
    if args.analysis_size < 64:
        parser.error("--analysis-size must be at least 64")
    if not (16 <= args.patch_size <= args.analysis_size):
        parser.error("--patch-size must be in [16, analysis-size]")
    if args.patches_per_image < 1:
        parser.error("--patches-per-image must be positive")
    if not (0.05 <= args.test_ratio < 0.5):
        parser.error("--test-ratio must be in [0.05, 0.5)")
    if not (0.05 <= args.val_ratio < 1.0 - args.test_ratio):
        parser.error("invalid --val-ratio")
    if args.bootstrap_repeats < 0:
        parser.error("--bootstrap-repeats must be non-negative")
    return args


def discover_images(root: Path) -> list[Path]:
    images = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.as_posix(),
    )
    if not images:
        raise ValueError(f"No thermal images found under {root}")
    return images


def stable_seed(global_seed: int, domain: str, path: Path) -> int:
    payload = f"{global_seed}\0{domain}\0{path.as_posix()}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def load_normalized_gray(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        image.load()
        gray = image.convert("L")
        resampling = getattr(Image, "Resampling", Image)
        gray = gray.resize((size, size), resample=resampling.BICUBIC)
        array = np.asarray(gray, dtype=np.float32) / 255.0
    low, high = np.percentile(array, (1.0, 99.0))
    if high - low < 1e-6:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0.0, 1.0).astype(np.float32)


def blur_array(array: np.ndarray, radius: float) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(array * 255.0 + 0.5, 0, 255)), mode="L")
    image = image.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(image, dtype=np.float32) / 255.0


def normalized_histogram(
    values: np.ndarray, bins: int, value_range: tuple[float, float]
) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    hist = hist.astype(np.float64)
    return (hist / max(float(hist.sum()), 1.0)).astype(np.float32)


def radial_power_spectrum(residual: np.ndarray, bins: int = 16) -> np.ndarray:
    window_y = np.hanning(residual.shape[0]).astype(np.float32)
    window_x = np.hanning(residual.shape[1]).astype(np.float32)
    windowed = residual * window_y[:, None] * window_x[None, :]
    spectrum = np.fft.fftshift(np.fft.fft2(windowed))
    power = np.abs(spectrum) ** 2
    yy, xx = np.indices(power.shape)
    cy = (power.shape[0] - 1) / 2.0
    cx = (power.shape[1] - 1) / 2.0
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    radius = radius / max(float(radius.max()), 1e-6)
    output = np.zeros(bins, dtype=np.float64)
    for index in range(bins):
        selected = (radius >= index / bins) & (radius < (index + 1) / bins)
        if np.any(selected):
            output[index] = float(power[selected].mean())
    output = np.log1p(output)
    return (output / max(float(output.sum()), 1e-12)).astype(np.float32)


def gradient_orientation_histogram(
    gx: np.ndarray, gy: np.ndarray, bins: int = 12
) -> np.ndarray:
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    hist, _ = np.histogram(
        angle,
        bins=bins,
        range=(0.0, np.pi),
        weights=magnitude,
    )
    hist = hist.astype(np.float64)
    return (hist / max(float(hist.sum()), 1e-12)).astype(np.float32)


def jpeg_block_ratio(array: np.ndarray) -> tuple[float, float]:
    vertical = np.abs(np.diff(array, axis=1))
    horizontal = np.abs(np.diff(array, axis=0))
    vertical_indices = np.arange(vertical.shape[1])
    horizontal_indices = np.arange(horizontal.shape[0])
    vertical_boundary = (vertical_indices + 1) % 8 == 0
    horizontal_boundary = (horizontal_indices + 1) % 8 == 0

    def ratio(values: np.ndarray, boundary: np.ndarray, axis: int) -> float:
        boundary_values = np.take(values, np.flatnonzero(boundary), axis=axis)
        other_values = np.take(values, np.flatnonzero(~boundary), axis=axis)
        return float(boundary_values.mean() / max(float(other_values.mean()), 1e-8))

    return ratio(vertical, vertical_boundary, 1), ratio(horizontal, horizontal_boundary, 0)


def patch_descriptor(patch: np.ndarray) -> np.ndarray:
    patch_mean = float(patch.mean())
    patch_std = float(patch.std())
    standardized = (patch - patch_mean) / max(patch_std, 1e-4)
    standardized = np.clip(standardized, -4.0, 4.0)

    # Remove low-frequency object/scene layout before measuring synthesis artifacts.
    normalized_for_blur = (standardized + 4.0) / 8.0
    low_frequency = blur_array(normalized_for_blur, radius=2.0) * 8.0 - 4.0
    residual = standardized - low_frequency
    residual_scale = max(float(np.median(np.abs(residual))) * 1.4826, 1e-4)
    residual_normalized = np.clip(residual / residual_scale, -6.0, 6.0)

    gy, gx = np.gradient(standardized)
    magnitude = np.sqrt(gx * gx + gy * gy)
    magnitude_scale = max(float(np.percentile(magnitude, 95.0)), 1e-4)
    magnitude_normalized = np.clip(magnitude / magnitude_scale, 0.0, 2.0)
    laplacian = (
        -4.0 * standardized
        + np.roll(standardized, 1, axis=0)
        + np.roll(standardized, -1, axis=0)
        + np.roll(standardized, 1, axis=1)
        + np.roll(standardized, -1, axis=1)
    )

    row_means = residual.mean(axis=1)
    column_means = residual.mean(axis=0)
    block_vertical, block_horizontal = jpeg_block_ratio(patch)
    scalar = np.asarray(
        [
            patch_mean,
            patch_std,
            residual_scale,
            float(residual.std()),
            float(np.var(laplacian)),
            float(row_means.std()),
            float(column_means.std()),
            float(np.std(np.diff(row_means))),
            float(np.std(np.diff(column_means))),
            block_vertical,
            block_horizontal,
            float(np.mean(patch <= 1.0 / 255.0)),
            float(np.mean(patch >= 254.0 / 255.0)),
            float(len(np.unique(np.uint8(patch * 255.0 + 0.5))) / 256.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            normalized_histogram(residual_normalized, 24, (-6.0, 6.0)),
            normalized_histogram(magnitude_normalized, 16, (0.0, 2.0)),
            normalized_histogram(np.clip(laplacian, -6.0, 6.0), 16, (-6.0, 6.0)),
            radial_power_spectrum(residual_normalized, bins=16),
            gradient_orientation_histogram(gx, gy, bins=12),
            scalar,
        ]
    ).astype(np.float32)


def image_descriptor(
    path: Path,
    domain_name: str,
    analysis_size: int,
    patch_size: int,
    patches_per_image: int,
    seed: int,
) -> np.ndarray:
    array = load_normalized_gray(path, analysis_size)
    rng = np.random.default_rng(stable_seed(seed, domain_name, path))
    maximum = analysis_size - patch_size
    descriptors = []
    # Always include the central crop and use random crops for the remainder.
    coordinates = [(maximum // 2, maximum // 2)]
    for _ in range(max(0, patches_per_image - 1)):
        y = int(rng.integers(0, maximum + 1))
        x = int(rng.integers(0, maximum + 1))
        coordinates.append((y, x))
    for y, x in coordinates:
        descriptors.append(patch_descriptor(array[y:y + patch_size, x:x + patch_size]))
    matrix = np.stack(descriptors, axis=0)
    # Image-level aggregation prevents patches from one image leaking across splits.
    return np.concatenate(
        [
            matrix.mean(axis=0),
            matrix.std(axis=0),
            np.percentile(matrix, 10.0, axis=0),
            np.percentile(matrix, 90.0, axis=0),
        ]
    ).astype(np.float32)


def extract_domain_features(
    domain: Domain,
    args: argparse.Namespace,
) -> tuple[np.ndarray, list[str]]:
    images = discover_images(domain.path)
    rng = random.Random(stable_seed(args.seed, domain.name, domain.path))
    if len(images) > args.max_images_per_domain:
        images = sorted(rng.sample(images, args.max_images_per_domain), key=lambda p: p.as_posix())
    features = []
    for index, path in enumerate(images, start=1):
        features.append(
            image_descriptor(
                path,
                domain.name,
                args.analysis_size,
                args.patch_size,
                args.patches_per_image,
                args.seed,
            )
        )
        if index % 100 == 0 or index == len(images):
            print(f"[{domain.name}] extracted {index}/{len(images)}", flush=True)
    matrix = np.stack(features, axis=0)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite artifact features detected in {domain.name}")
    return matrix, [str(path) for path in images]


def split_pair(
    labels: np.ndarray,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, np.ndarray]:
    indices = np.arange(len(labels))
    train_val, test = train_test_split(
        indices,
        test_size=test_ratio,
        random_state=seed,
        stratify=labels,
    )
    relative_val_ratio = val_ratio / (1.0 - test_ratio)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_ratio,
        random_state=seed + 1,
        stratify=labels[train_val],
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def domain_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predictions = (scores >= 0.5).astype(np.int64)
    auc = float(roc_auc_score(labels, scores))
    balanced_accuracy = float(balanced_accuracy_score(labels, predictions))
    separability_auc = max(auc, 1.0 - auc)
    separability_balanced_accuracy = max(balanced_accuracy, 1.0 - balanced_accuracy)
    proxy_a_distance = float(np.clip(4.0 * separability_balanced_accuracy - 2.0, 0.0, 2.0))
    return {
        "auroc": auc,
        "separability_auroc": separability_auc,
        "balanced_accuracy": balanced_accuracy,
        "proxy_a_distance": proxy_a_distance,
    }


def bootstrap_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    repeats: int,
    seed: int,
) -> dict[str, list[float]] | None:
    if repeats == 0:
        return None
    rng = np.random.default_rng(seed)
    values = {"separability_auroc": [], "balanced_accuracy": [], "proxy_a_distance": []}
    for _ in range(repeats):
        selected = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[selected])) != 2:
            continue
        metrics = domain_metrics(labels[selected], scores[selected])
        for key in values:
            values[key].append(metrics[key])
    return {
        key: [
            float(np.percentile(items, 2.5)),
            float(np.percentile(items, 97.5)),
        ]
        for key, items in values.items()
    }


def classify_pair(
    first_name: str,
    first_features: np.ndarray,
    second_name: str,
    second_features: np.ndarray,
    comparison_type: str,
    args: argparse.Namespace,
) -> dict:
    count = min(len(first_features), len(second_features))
    pair_seed = stable_seed(args.seed, first_name, Path(second_name))
    rng = np.random.default_rng(pair_seed)
    first = first_features[rng.choice(len(first_features), count, replace=False)]
    second = second_features[rng.choice(len(second_features), count, replace=False)]
    features = np.concatenate([first, second], axis=0)
    labels = np.concatenate(
        [np.zeros(count, dtype=np.int64), np.ones(count, dtype=np.int64)]
    )
    splits = split_pair(labels, args.test_ratio, args.val_ratio, pair_seed % (2**32 - 1))

    best_c = None
    best_auc = -math.inf
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=3000,
                random_state=args.seed,
            ),
        )
        classifier.fit(features[splits["train"]], labels[splits["train"]])
        scores = classifier.predict_proba(features[splits["val"]])[:, 1]
        auc = float(roc_auc_score(labels[splits["val"]], scores))
        separability_auc = max(auc, 1.0 - auc)
        if separability_auc > best_auc:
            best_auc = separability_auc
            best_c = c_value

    fit_indices = np.concatenate([splits["train"], splits["val"]])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=best_c,
            class_weight="balanced",
            max_iter=3000,
            random_state=args.seed,
        ),
    )
    classifier.fit(features[fit_indices], labels[fit_indices])
    test_scores = classifier.predict_proba(features[splits["test"]])[:, 1]
    test_labels = labels[splits["test"]]
    metrics = domain_metrics(test_labels, test_scores)
    bootstrap = bootstrap_metrics(
        test_labels,
        test_scores,
        args.bootstrap_repeats,
        (pair_seed + 17) % (2**32 - 1),
    )
    return {
        "comparison_type": comparison_type,
        "domain_0": first_name,
        "domain_1": second_name,
        "samples_per_domain": count,
        "test_samples": len(test_labels),
        "selected_C": best_c,
        "validation_separability_auroc": best_auc,
        "test_auroc": metrics["auroc"],
        "test_separability_auroc": metrics["separability_auroc"],
        "test_balanced_accuracy": metrics["balanced_accuracy"],
        "test_proxy_a_distance": metrics["proxy_a_distance"],
        "bootstrap_95ci": bootstrap,
    }


def main() -> int:
    args = parse_args()
    domains = args.real_domains + args.synthetic_domains
    for domain in domains:
        object.__setattr__(domain, "path", domain.path.expanduser().resolve())
        if not domain.path.is_dir():
            raise FileNotFoundError(f"Domain directory not found: {domain.path}")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    feature_map: dict[str, np.ndarray] = {}
    domain_summary = {}
    for domain in domains:
        features, paths = extract_domain_features(domain, args)
        feature_map[domain.name] = features
        domain_summary[domain.name] = {
            "kind": domain.kind,
            "root": str(domain.path),
            "image_count_used": len(paths),
            "feature_dim": int(features.shape[1]),
        }

    rows = []
    # Real-vs-real reference comparisons quantify natural cross-dataset/sensor gap.
    for first_index, first in enumerate(args.real_domains):
        for second in args.real_domains[first_index + 1:]:
            rows.append(
                classify_pair(
                    first.name,
                    feature_map[first.name],
                    second.name,
                    feature_map[second.name],
                    "real_vs_real_reference",
                    args,
                )
            )

    for real in args.real_domains:
        for synthetic in args.synthetic_domains:
            rows.append(
                classify_pair(
                    real.name,
                    feature_map[real.name],
                    synthetic.name,
                    feature_map[synthetic.name],
                    "real_vs_synthetic",
                    args,
                )
            )

    real_reference_pads = [
        row["test_proxy_a_distance"]
        for row in rows
        if row["comparison_type"] == "real_vs_real_reference"
    ]
    reference_mean = float(np.mean(real_reference_pads)) if real_reference_pads else None
    reference_max = float(np.max(real_reference_pads)) if real_reference_pads else None
    for row in rows:
        if row["comparison_type"] == "real_vs_synthetic" and reference_mean is not None:
            row["pad_excess_over_real_real_mean"] = max(
                0.0, row["test_proxy_a_distance"] - reference_mean
            )
            row["pad_excess_over_real_real_max"] = max(
                0.0, row["test_proxy_a_distance"] - reference_max
            )
        else:
            row["pad_excess_over_real_real_mean"] = None
            row["pad_excess_over_real_real_max"] = None

    csv_path = args.output_dir / "thermal_artifact_discriminator.csv"
    fieldnames = (
        "comparison_type",
        "domain_0",
        "domain_1",
        "samples_per_domain",
        "test_samples",
        "selected_C",
        "validation_separability_auroc",
        "test_auroc",
        "test_separability_auroc",
        "test_balanced_accuracy",
        "test_proxy_a_distance",
        "pad_excess_over_real_real_mean",
        "pad_excess_over_real_real_max",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "warning": (
            "Local artifact features suppress semantic content but cannot prove physical "
            "thermal fidelity. Interpret real-vs-synthetic separability relative to the "
            "real-vs-real cross-dataset/sensor reference."
        ),
        "seed": args.seed,
        "analysis": {
            "analysis_size": args.analysis_size,
            "patch_size": args.patch_size,
            "patches_per_image": args.patches_per_image,
            "max_images_per_domain": args.max_images_per_domain,
            "bootstrap_repeats": args.bootstrap_repeats,
            "feature_family": (
                "grayscale local high-pass residual/noise spectrum/gradient/fixed-pattern/"
                "quantization/block artifact statistics; image-level aggregation"
            ),
        },
        "domains": domain_summary,
        "real_real_reference": {
            "comparison_count": len(real_reference_pads),
            "proxy_a_distance_mean": reference_mean,
            "proxy_a_distance_max": reference_max,
        },
        "comparisons": rows,
    }
    report_path = args.output_dir / "thermal_artifact_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"CSV report : {csv_path}")
    print(f"JSON report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
