#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fair direct-feature mIoU comparison for RGB and RGB+auxiliary checkpoints.

This evaluates the dense visual-text correlation before CATSeg's decoder.  A
checkpoint containing ``visual.x_branch``/``visual.x_fusion_blocks`` is loaded
with the auxiliary architecture and receives the paired auxiliary image via
``modal_x``.  Plain CLIP checkpoints receive RGB only.  Every model is scored
on exactly the same RGB/auxiliary/TrainID-mask sample list.

The output is an auxiliary ablation of the distilled representation, not the
final CATSeg decoder mIoU.  Use the latter as the paper's primary segmentation
result and this script as evidence for the distillation module itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import eval_direct_feature_miou_rgb_nir as legacy  # noqa: E402
from prompts.imagenet_template import openai_imagenet_template  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MASK_EXTENSIONS = (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg")
MODAL_KEY_PARTS = ("visual.x_branch.", "visual.x_fusion_blocks.")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: Path
    use_aux: bool


@dataclass(frozen=True)
class Sample:
    rgb: Path
    gt: Path
    aux: Optional[Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare dense visual-text mIoU while correctly forwarding paired "
            "auxiliary-modal images into Modal-X checkpoints."
        )
    )
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--gt-root", type=Path, required=True)
    parser.add_argument(
        "--aux-root",
        type=Path,
        default=None,
        help="Paired NIR/thermal/auxiliary image root; required if any model uses Modal-X.",
    )
    parser.add_argument(
        "--class-file",
        type=Path,
        required=True,
        help="TXT/JSON classes in exact TrainID order; one class per line/item.",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        required=True,
        help="Original EVA checkpoint used to construct the architecture before loading distilled weights.",
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=CHECKPOINT",
        help="Repeat for every comparison model.",
    )
    parser.add_argument(
        "--force-rgb",
        action="append",
        default=[],
        metavar="NAME",
        help="Force a named model to RGB-only instead of checkpoint auto-detection.",
    )
    parser.add_argument(
        "--force-aux",
        action="append",
        default=[],
        metavar="NAME",
        help="Force a named model to use the auxiliary branch.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("multimodal_miou_results"))
    parser.add_argument("--clip-type", default="EVA02-CLIP-B-16")
    parser.add_argument("--pretrained", default="eva")
    parser.add_argument("--mode", default="csa")
    parser.add_argument("--model-input-square", type=int, default=560)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--max-images", type=int, default=0, help="0 evaluates every paired image.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument(
        "--gt-strip-stem-suffix",
        action="append",
        default=[],
        help="Suffix removed when resolving GT, e.g. N maps 00045N.png to 00045.png.",
    )
    parser.add_argument(
        "--aux-replace-from",
        default="",
        help="Optional substring in the RGB relative path to replace for auxiliary pairing.",
    )
    parser.add_argument("--aux-replace-to", default="")
    parser.add_argument(
        "--aux-grayscale",
        action="store_true",
        help="Convert auxiliary input to grayscale then replicate to 3 channels (recommended for raw NIR/thermal).",
    )
    parser.add_argument(
        "--allow-aux-resize",
        action="store_true",
        help="Resize auxiliary images to RGB geometry if their sizes differ; otherwise fail.",
    )
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--no-verify-aux-effect",
        action="store_true",
        help="Disable the first-sample RGB-only vs RGB+auxiliary forward check.",
    )
    parser.add_argument("--aux-effect-eps", type=float, default=1e-10)
    return parser.parse_args()


def resolve_existing(path: Path, label: str, *, directory: Optional[bool] = None) -> Path:
    path = path.expanduser().resolve()
    ok = path.is_dir() if directory is True else path.is_file() if directory is False else path.exists()
    if not ok:
        kind = "directory" if directory is True else "file" if directory is False else "path"
        raise FileNotFoundError(f"{label} {kind} does not exist: {path}")
    return path


def checkpoint_has_aux(checkpoint: Path) -> bool:
    _, state_dict, _ = legacy._load_checkpoint_payload(checkpoint)
    return any(any(part in key for part in MODAL_KEY_PARTS) for key in state_dict)


def parse_models(args: argparse.Namespace) -> List[ModelSpec]:
    force_rgb = set(args.force_rgb)
    force_aux = set(args.force_aux)
    overlap = force_rgb & force_aux
    if overlap:
        raise ValueError(f"Models cannot be both --force-rgb and --force-aux: {sorted(overlap)}")

    specs: List[ModelSpec] = []
    names = set()
    for raw in args.model:
        if "=" not in raw:
            raise ValueError(f"--model must be NAME=CHECKPOINT, got: {raw}")
        name, raw_path = raw.split("=", 1)
        name = name.strip()
        if not name or name in names:
            raise ValueError(f"Model names must be non-empty and unique: {name!r}")
        checkpoint = resolve_existing(Path(raw_path.strip()), f"checkpoint for {name}", directory=False)
        detected = checkpoint_has_aux(checkpoint)
        use_aux = True if name in force_aux else False if name in force_rgb else detected
        print(f"[MODEL] {name}: {'RGB+aux' if use_aux else 'RGB'}, auto_detected_aux={detected}")
        specs.append(ModelSpec(name=name, checkpoint=checkpoint, use_aux=use_aux))
        names.add(name)

    unknown = (force_rgb | force_aux) - names
    if unknown:
        raise ValueError(f"Unknown model names in modality overrides: {sorted(unknown)}")
    if len(specs) < 2:
        raise ValueError("At least two --model entries are required for comparison.")
    return specs


def list_images(root: Path) -> List[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def relative_to_or_name(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return Path(path.name)


def unique_paths(paths: Iterable[Path]) -> Iterable[Path]:
    seen = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            yield path


def resolve_gt(rgb: Path, rgb_root: Path, gt_root: Path, strip_suffixes: Sequence[str]) -> Optional[Path]:
    relative = relative_to_or_name(rgb, rgb_root)
    stems = [relative.stem]
    for suffix in strip_suffixes:
        if suffix and relative.stem.endswith(suffix) and len(relative.stem) > len(suffix):
            stems.append(relative.stem[: -len(suffix)])
    candidates: List[Path] = [gt_root / relative]
    for stem in stems:
        for ext in MASK_EXTENSIONS:
            candidates.extend((gt_root / relative.parent / f"{stem}{ext}", gt_root / f"{stem}{ext}"))
    for candidate in unique_paths(candidates):
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_aux(
    rgb: Path,
    rgb_root: Path,
    aux_root: Path,
    replace_from: str,
    replace_to: str,
) -> Optional[Path]:
    relative = relative_to_or_name(rgb, rgb_root)
    relative_variants = [relative]
    if replace_from:
        relative_variants.append(Path(relative.as_posix().replace(replace_from, replace_to)))
    candidates: List[Path] = []
    for rel in relative_variants:
        candidates.append(aux_root / rel)
        for ext in IMAGE_EXTENSIONS:
            candidates.extend((aux_root / rel.parent / f"{rel.stem}{ext}", aux_root / f"{rel.stem}{ext}"))
    for candidate in unique_paths(candidates):
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_mask(path: Path, num_classes: int, ignore_index: int) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] >= 3:
        if np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 0], array[..., 2]):
            array = array[..., 0]
        else:
            raise ValueError(f"GT must be a single-channel TrainID mask, not an RGB palette image: {path}")
    if array.ndim != 2:
        raise ValueError(f"GT must be HxW, got shape={array.shape}: {path}")
    array = array.astype(np.int64, copy=False)
    invalid = (array != ignore_index) & ((array < 0) | (array >= num_classes))
    if np.any(invalid):
        values = np.unique(array[invalid])[:30].tolist()
        raise ValueError(f"GT values outside [0,{num_classes - 1}] or ignore={ignore_index}: {values} in {path}")
    return array


def build_samples(args: argparse.Namespace, require_aux: bool, num_classes: int) -> Tuple[List[Sample], List[Dict[str, str]]]:
    rgb_paths = list_images(args.rgb_root)
    if not rgb_paths:
        raise RuntimeError(f"No RGB images found under {args.rgb_root}")
    samples: List[Sample] = []
    skipped: List[Dict[str, str]] = []
    for rgb in rgb_paths:
        gt = resolve_gt(rgb, args.rgb_root, args.gt_root, args.gt_strip_stem_suffix)
        aux = (
            resolve_aux(rgb, args.rgb_root, args.aux_root, args.aux_replace_from, args.aux_replace_to)
            if require_aux
            else None
        )
        reason = "missing_gt" if gt is None else "missing_aux" if require_aux and aux is None else ""
        if reason:
            skipped.append({"rgb": str(rgb), "gt": str(gt or ""), "aux": str(aux or ""), "reason": reason})
            continue
        assert gt is not None
        # Validate masks before model evaluation so every model gets the same set.
        load_mask(gt, num_classes, args.ignore_index)
        samples.append(Sample(rgb=rgb.resolve(), gt=gt, aux=aux))

    if args.max_images > 0 and len(samples) > args.max_images:
        rng = random.Random(args.seed)
        samples = sorted(rng.sample(samples, args.max_images), key=lambda item: str(item.rgb))
    if not samples:
        raise RuntimeError("No RGB/GT/auxiliary samples could be paired.")
    print(f"[DATA] paired={len(samples)}, skipped={len(skipped)}, require_aux={require_aux}")
    return samples, skipped


def split_class_queries(class_names: Sequence[str]) -> Tuple[List[str], List[int]]:
    queries: List[str] = []
    indices: List[int] = []
    for class_id, line in enumerate(class_names):
        aliases = [item.strip() for item in line.split("; ") if item.strip()]
        if not aliases:
            raise ValueError(f"Class {class_id} has no valid name")
        queries.extend(aliases)
        indices.extend([class_id] * len(aliases))
    return queries, indices


@torch.inference_mode()
def refresh_query_features(model: torch.nn.Module, class_names: Sequence[str], device: torch.device) -> None:
    """Recompute prompts after distilled text weights have been loaded."""
    queries, indices = split_class_queries(class_names)
    features = []
    for query_word in tqdm(queries, desc="Text prompts", leave=False):
        tokens = model.tokenizer([template(query_word) for template in openai_imagenet_template]).to(device)
        encoded = F.normalize(model.clip.encode_text(tokens).float(), dim=-1)
        encoded = F.normalize(encoded.mean(dim=0), dim=0)
        features.append(encoded.unsqueeze(0))
    model.query_features = torch.cat(features, dim=0).detach()
    model.query_idx = torch.tensor(indices, dtype=torch.int64, device=device)
    model.num_queries = len(queries)
    model.num_classes = len(class_names)
    model.dtype = model.query_features.dtype


def collapse_query_correlations(correlation: np.ndarray, query_idx: torch.Tensor, num_classes: int) -> np.ndarray:
    query_idx_np = query_idx.detach().cpu().numpy().astype(np.int64)
    correlation = legacy.normalize_corr_shape(correlation, len(query_idx_np))
    if correlation.shape[0] == num_classes and np.array_equal(query_idx_np, np.arange(num_classes)):
        return correlation
    output = np.empty((num_classes, *correlation.shape[1:]), dtype=np.float32)
    for class_id in range(num_classes):
        selected = correlation[query_idx_np == class_id]
        if selected.shape[0] == 0:
            raise ValueError(f"No text query maps to class {class_id}")
        output[class_id] = selected.mean(axis=0)
    return output


def configure_legacy(args: argparse.Namespace) -> None:
    legacy.BASE_CHECKPOINT = args.base_checkpoint
    legacy.CLIP_TYPE = args.clip_type
    legacy.PRETRAINED = args.pretrained
    legacy.MODE = args.mode
    legacy.MODEL_INPUT_SQUARE = args.model_input_square
    legacy.DISABLE_XFORMERS = False
    legacy.VERIFY_NIR_EFFECT = not args.no_verify_aux_effect
    legacy.NIR_EFFECT_EPS = args.aux_effect_eps
    legacy.RAISE_IF_NIR_HAS_NO_EFFECT = True


def matched_checkpoint_report(model: torch.nn.Module, checkpoint: Path) -> Dict[str, Any]:
    """Verify that checkpoint tensors resolve to the wrapper and sample loaded values."""
    _, state_dict, source = legacy._load_checkpoint_payload(checkpoint)
    target = model.state_dict()
    matches: List[Tuple[str, str, torch.Tensor]] = []
    source_numel = 0
    matched_numel = 0
    for source_key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        source_numel += value.numel()
        for target_key in legacy._checkpoint_key_variants_for_wrapper(source_key):
            if target_key in target and tuple(target[target_key].shape) == tuple(value.shape):
                matches.append((source_key, target_key, value))
                matched_numel += value.numel()
                break
    if not matches:
        raise RuntimeError(f"No checkpoint tensors match the constructed model: {checkpoint}")

    # Compare a deterministic spread of tensors.  This catches the common case
    # where strict=False silently ignored an entire distilled branch/prefix.
    positions = np.linspace(0, len(matches) - 1, num=min(24, len(matches)), dtype=int)
    checked = []
    mismatched = []
    for position in np.unique(positions):
        source_key, target_key, source_value = matches[int(position)]
        actual = target[target_key].detach().cpu().float()
        expected = source_value.detach().cpu().float()
        max_abs = float((actual - expected).abs().max())
        ok = bool(torch.allclose(actual, expected, rtol=1e-4, atol=1e-6))
        row = {"source_key": source_key, "target_key": target_key, "max_abs_difference": max_abs}
        checked.append(row)
        if not ok:
            mismatched.append(row)
    if mismatched:
        raise RuntimeError(
            "Checkpoint appears not to be loaded into the constructed model; sampled tensor mismatch: "
            + json.dumps(mismatched[:3], ensure_ascii=False)
        )
    report = {
        "state_dict_source": source,
        "checkpoint_tensor_count": len(state_dict),
        "matched_tensor_count": len(matches),
        "matched_source_numel_fraction": matched_numel / max(source_numel, 1),
        "sampled_value_checks": checked,
    }
    print(
        f"[CHECKPOINT] matched={len(matches)}/{len(state_dict)} tensors, "
        f"source_numel_coverage={report['matched_source_numel_fraction']:.2%}, sampled_values=OK"
    )
    return report


def build_model(spec: ModelSpec, class_names: Sequence[str], name_file: Path, args: argparse.Namespace, device: torch.device):
    model = legacy.build_direct_model(
        checkpoint=spec.checkpoint,
        name_file=name_file,
        device=device,
        model_name=spec.name,
        use_nir=spec.use_aux,
    )
    modal_info = legacy.enable_and_check_modal_x(model, spec.name) if spec.use_aux else None
    refresh_query_features(model, class_names, device)
    checkpoint_report = matched_checkpoint_report(model, spec.checkpoint)
    model.eval()
    return model, modal_info, checkpoint_report


def prepare_pair(sample: Sample, args: argparse.Namespace, device: torch.device):
    with Image.open(sample.rgb) as handle:
        raw_rgb = handle.convert("RGB").copy()
    model_rgb = legacy.prepare_pil_for_eva(raw_rgb, args.model_input_square)
    rgb_tensor = legacy.build_img_tensor(model_rgb, device)
    aux_tensor = None
    if sample.aux is not None:
        with Image.open(sample.aux) as handle:
            raw_aux = handle.convert("L" if args.aux_grayscale else "RGB")
            if args.aux_grayscale:
                raw_aux = raw_aux.convert("RGB")
            else:
                raw_aux = raw_aux.copy()
        if raw_aux.size != raw_rgb.size:
            if not args.allow_aux_resize:
                raise ValueError(
                    f"RGB/aux geometry differs for {sample.rgb}: {raw_rgb.size} vs {raw_aux.size}; "
                    "use --allow-aux-resize only if the two sensors are already registered."
                )
            raw_aux = raw_aux.resize(raw_rgb.size, resample=getattr(Image, "Resampling", Image).BILINEAR)
        model_aux = legacy.prepare_pil_for_eva(raw_aux, args.model_input_square)
        aux_tensor = legacy.build_img_tensor(model_aux, device)
    return raw_rgb, model_rgb, rgb_tensor, aux_tensor


def save_prediction(prediction: np.ndarray, sample: Sample, rgb_root: Path, root: Path) -> str:
    relative = relative_to_or_name(sample.rgb, rgb_root).with_suffix(".png")
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.uint8 if int(prediction.max(initial=0)) <= 255 else np.uint16
    Image.fromarray(prediction.astype(dtype)).save(destination)
    return str(destination.resolve())


def evaluate_model(
    spec: ModelSpec,
    samples: Sequence[Sample],
    class_names: Sequence[str],
    name_file: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    model, modal_info, checkpoint_report = build_model(spec, class_names, name_file, args, device)
    num_classes = len(class_names)
    total_hist = np.zeros((num_classes, num_classes), dtype=np.int64)
    rows: List[Dict[str, Any]] = []
    per_image_hists = []
    aux_effect_delta = None

    for sample_index, sample in enumerate(tqdm(samples, desc=f"mIoU {spec.name}")):
        gt = load_mask(sample.gt, num_classes, args.ignore_index)
        raw_rgb, model_rgb, rgb_tensor, aux_tensor = prepare_pair(sample, args, device)
        if spec.use_aux:
            if aux_tensor is None:
                raise RuntimeError(f"Auxiliary tensor is missing for Modal-X model: {sample.rgb}")
            raw_correlation = legacy.logits_per_query_cosine_modal_x_np(model, rgb_tensor, aux_tensor)
        else:
            raw_correlation = legacy.logits_per_query_cosine_np(model, rgb_tensor)
        correlation = collapse_query_correlations(raw_correlation, model.query_idx, num_classes)

        if spec.use_aux and sample_index == 0 and not args.no_verify_aux_effect:
            rgb_only_raw = legacy.logits_per_query_cosine_np(model, rgb_tensor)
            rgb_only = collapse_query_correlations(rgb_only_raw, model.query_idx, num_classes)
            if rgb_only.shape != correlation.shape:
                rgb_only = F.interpolate(
                    torch.from_numpy(rgb_only).unsqueeze(0),
                    size=correlation.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )[0].numpy()
            aux_effect_delta = float(np.mean(np.abs(correlation - rgb_only)))
            print(f"[AUX CHECK] {spec.name}: mean_abs_delta={aux_effect_delta:.8e}")
            if aux_effect_delta <= args.aux_effect_eps:
                raise RuntimeError(
                    f"{spec.name}: RGB-only and RGB+aux correlations are effectively identical; "
                    "the auxiliary branch may not be active."
                )

        correlation = legacy.crop_corr_to_content(correlation, raw_rgb.size, model_rgb.size)
        prediction = legacy.correlation_to_prediction(correlation, gt.shape[0], gt.shape[1])
        hist = legacy.fast_hist(prediction, gt, num_classes, args.ignore_index)
        image_metrics = legacy.metrics_from_hist(hist)
        total_hist += hist
        per_image_hists.append(hist)
        prediction_path = (
            save_prediction(prediction, sample, args.rgb_root, args.output_dir / "predictions" / spec.name)
            if args.save_predictions
            else ""
        )
        rows.append(
            {
                "sample_id": str(relative_to_or_name(sample.rgb, args.rgb_root)),
                "rgb": str(sample.rgb),
                "aux": str(sample.aux or ""),
                "gt": str(sample.gt),
                "prediction": prediction_path,
                "image_miou": image_metrics["miou"],
                "pixel_accuracy": image_metrics["pixel_accuracy"],
                "valid_pixels": image_metrics["valid_pixels"],
            }
        )

    metrics = legacy.metrics_from_hist(total_hist)
    result = {
        "name": spec.name,
        "checkpoint": str(spec.checkpoint),
        "modality": "RGB+aux" if spec.use_aux else "RGB",
        "use_aux": spec.use_aux,
        "metrics": metrics,
        "hist": total_hist,
        "per_image_hists": np.stack(per_image_hists),
        "per_image": rows,
        "modal_info": modal_info,
        "checkpoint_report": checkpoint_report,
        "aux_effect_mean_abs_delta": aux_effect_delta,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def bootstrap_miou_difference(
    ours_hists: np.ndarray,
    other_hists: np.ndarray,
    samples: int,
    confidence: float,
    seed: int,
) -> Dict[str, float]:
    if ours_hists.shape != other_hists.shape:
        raise ValueError("Paired model results do not contain the same sample histograms")
    rng = np.random.default_rng(seed)
    count = ours_hists.shape[0]
    differences = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selected = rng.integers(0, count, size=count)
        ours = legacy.metrics_from_hist(ours_hists[selected].sum(axis=0))["miou"]
        other = legacy.metrics_from_hist(other_hists[selected].sum(axis=0))["miou"]
        differences[index] = ours - other
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(differences, [alpha, 1.0 - alpha])
    observed = (
        legacy.metrics_from_hist(ours_hists.sum(axis=0))["miou"]
        - legacy.metrics_from_hist(other_hists.sum(axis=0))["miou"]
    )
    return {
        "miou_difference": float(observed),
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_probability_non_positive": float(np.mean(differences <= 0.0)),
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_outputs(
    results: Sequence[Dict[str, Any]],
    class_names: Sequence[str],
    samples: Sequence[Sample],
    skipped: Sequence[Dict[str, str]],
    comparisons: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "modality", "checkpoint", "num_images", "miou_percent", "pixel_accuracy_percent", "mean_accuracy_percent", "valid_pixels", "aux_effect_mean_abs_delta"],
        )
        writer.writeheader()
        for result in results:
            metrics = result["metrics"]
            writer.writerow(
                {
                    "model": result["name"],
                    "modality": result["modality"],
                    "checkpoint": result["checkpoint"],
                    "num_images": len(result["per_image"]),
                    "miou_percent": metrics["miou"] * 100.0,
                    "pixel_accuracy_percent": metrics["pixel_accuracy"] * 100.0,
                    "mean_accuracy_percent": metrics["mean_accuracy"] * 100.0,
                    "valid_pixels": metrics["valid_pixels"],
                    "aux_effect_mean_abs_delta": result["aux_effect_mean_abs_delta"],
                }
            )

    with (args.output_dir / "per_class.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["class_id", "class_name"] + [f"{result['name']}_iou_percent" for result in results]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for class_id, class_name in enumerate(class_names):
            row: Dict[str, Any] = {"class_id": class_id, "class_name": class_name}
            for result in results:
                value = result["metrics"]["per_class_iou"][class_id]
                row[f"{result['name']}_iou_percent"] = None if np.isnan(value) else value * 100.0
            writer.writerow(row)

    with (args.output_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["sample_id", "rgb", "aux", "gt"]
        for result in results:
            fields.extend((f"{result['name']}_miou_percent", f"{result['name']}_pixel_accuracy_percent"))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, sample in enumerate(samples):
            row = {
                "sample_id": str(relative_to_or_name(sample.rgb, args.rgb_root)),
                "rgb": str(sample.rgb),
                "aux": str(sample.aux or ""),
                "gt": str(sample.gt),
            }
            for result in results:
                image_row = result["per_image"][index]
                row[f"{result['name']}_miou_percent"] = image_row["image_miou"] * 100.0
                row[f"{result['name']}_pixel_accuracy_percent"] = image_row["pixel_accuracy"] * 100.0
            writer.writerow(row)

    with (args.output_dir / "pairwise_bootstrap.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["reference_model", "comparison_model", "miou_difference_percent_point", "ci_low_percent_point", "ci_high_percent_point", "bootstrap_probability_non_positive"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in comparisons:
            writer.writerow(
                {
                    "reference_model": row["reference_model"],
                    "comparison_model": row["comparison_model"],
                    "miou_difference_percent_point": row["miou_difference"] * 100.0,
                    "ci_low_percent_point": row["ci_low"] * 100.0,
                    "ci_high_percent_point": row["ci_high"] * 100.0,
                    "bootstrap_probability_non_positive": row["bootstrap_probability_non_positive"],
                }
            )

    with (args.output_dir / "skipped_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rgb", "aux", "gt", "reason"])
        writer.writeheader()
        writer.writerows(skipped)

    payload = {
        "evaluation_type": "decoder-free dense visual-text correlation mIoU",
        "warning": "This is a distillation/representation ablation, not final CATSeg decoder mIoU.",
        "class_order_requirement": "class-file order must exactly match TrainID values 0..C-1",
        "arguments": vars(args),
        "num_samples": len(samples),
        "skipped_samples": skipped,
        "models": [
            {key: value for key, value in result.items() if key not in {"hist", "per_image_hists"}}
            for result in results
        ],
        "paired_bootstrap": comparisons,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if args.model_input_square <= 0:
        raise ValueError("--model-input-square must be positive for consistent letterbox alignment")
    if args.bootstrap_samples <= 0 or not 0.0 < args.confidence < 1.0:
        raise ValueError("Invalid bootstrap settings")
    args.rgb_root = resolve_existing(args.rgb_root, "RGB root", directory=True)
    args.gt_root = resolve_existing(args.gt_root, "GT root", directory=True)
    args.class_file = resolve_existing(args.class_file, "class file", directory=False)
    args.base_checkpoint = resolve_existing(args.base_checkpoint, "base checkpoint", directory=False)
    args.output_dir = args.output_dir.expanduser().resolve()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    specs = parse_models(args)
    require_aux = any(spec.use_aux for spec in specs)
    if require_aux:
        if args.aux_root is None:
            raise ValueError("--aux-root is required because at least one checkpoint contains Modal-X weights")
        args.aux_root = resolve_existing(args.aux_root, "auxiliary root", directory=True)

    class_names = legacy.load_class_names(args.class_file)
    samples, skipped = build_samples(args, require_aux, len(class_names))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name_file = args.output_dir / "class_names_trainid_order.txt"
    legacy.write_name_file(class_names, name_file)
    configure_legacy(args)

    results = [evaluate_model(spec, samples, class_names, name_file, args, device) for spec in specs]
    reference = results[-1]
    comparisons = []
    for index, other in enumerate(results[:-1]):
        comparison = bootstrap_miou_difference(
            reference["per_image_hists"],
            other["per_image_hists"],
            samples=args.bootstrap_samples,
            confidence=args.confidence,
            seed=args.seed + index,
        )
        comparison.update({"reference_model": reference["name"], "comparison_model": other["name"]})
        comparisons.append(comparison)

    write_outputs(results, class_names, samples, skipped, comparisons, args)
    print("\n=== Direct dense-feature mIoU ===")
    for result in results:
        metrics = result["metrics"]
        print(
            f"{result['name']:20s} {result['modality']:8s} "
            f"mIoU={metrics['miou'] * 100.0:.2f}% "
            f"mAcc={metrics['mean_accuracy'] * 100.0:.2f}% "
            f"pAcc={metrics['pixel_accuracy'] * 100.0:.2f}%"
        )
    for row in comparisons:
        print(
            f"{row['reference_model']} - {row['comparison_model']}: "
            f"{row['miou_difference'] * 100.0:+.2f} pp "
            f"({args.confidence:.0%} CI {row['ci_low'] * 100.0:+.2f}, {row['ci_high'] * 100.0:+.2f})"
        )
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
