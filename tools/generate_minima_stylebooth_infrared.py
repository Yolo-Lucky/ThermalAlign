#!/usr/bin/env python3
"""Dataset-safe wrapper around MINIMA's official StyleBooth IR generator.

The MINIMA model and inference implementation are imported from an existing
checkout.  This wrapper adds recursive discovery, deterministic sharding,
relative-path preservation, optional grayscale storage, label pairing and
JSONL manifests without changing the official infrared model itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

from generate_coco_sd_thermal import edge_alignment_f1


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ALGORITHM = "minima-official-stylebooth-infrared-v2-calibrated"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minima-root", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, default=None)
    parser.add_argument(
        "--instances-json",
        type=Path,
        default=None,
        help="COCO instances JSON; mutually exclusive with --label-root.",
    )
    parser.add_argument(
        "--adapter-model-path",
        type=Path,
        default=None,
        help="Defaults to MINIMA/data_engine/weights/stylebooth/step-210000.",
    )
    parser.add_argument("--style-guide-scale-text", type=float, default=7.5)
    parser.add_argument("--style-guide-scale-image", type=float, default=1.5)
    parser.add_argument("--big-enough-option", type=int, choices=(0, 1), default=1)
    parser.add_argument("--output-mode", choices=("official_rgb", "grayscale"), default="grayscale")
    parser.add_argument(
        "--real-style-root",
        type=Path,
        default=None,
        help="Optional real thermal training folder used only for pooled grayscale statistics.",
    )
    parser.add_argument("--histogram-match-strength", type=float, default=0.0)
    parser.add_argument("--style-reference-limit", type=int, default=256)
    parser.add_argument("--intensity-gamma", type=float, default=1.0)
    parser.add_argument("--contrast-scale", type=float, default=1.0)
    parser.add_argument("--sensor-blur-radius", type=float, default=0.0)
    parser.add_argument("--sensor-resolution-scale", type=float, default=1.0)
    parser.add_argument("--sensor-noise-std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--min-edge-f1", type=float, default=0.18)
    parser.add_argument("--edge-tolerance", type=int, default=2)
    parser.add_argument("--fail-low-alignment", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-missing-label", action="store_true")
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=3,
        help="Abort a shard after repeated inference failures instead of failing every image.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.label_root is not None and args.instances_json is not None:
        parser.error("--label-root and --instances-json are mutually exclusive")
    if args.style_guide_scale_text <= 0 or args.style_guide_scale_image <= 0:
        parser.error("Style guide scales must be positive")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Require 0 <= shard-index < num-shards")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not 1 <= args.quality <= 100:
        parser.error("--quality must be in [1,100]")
    if not 0 <= args.min_edge_f1 <= 1 or not 0 <= args.edge_tolerance <= 10:
        parser.error("Invalid edge alignment settings")
    if args.max_consecutive_failures <= 0:
        parser.error("--max-consecutive-failures must be positive")
    if not 0 <= args.histogram_match_strength <= 1:
        parser.error("--histogram-match-strength must be in [0,1]")
    if args.style_reference_limit <= 0:
        parser.error("--style-reference-limit must be positive")
    if (
        args.intensity_gamma <= 0
        or not 0 < args.contrast_scale <= 2
        or args.sensor_blur_radius < 0
        or not 0 < args.sensor_resolution_scale <= 1
        or args.sensor_noise_std < 0
    ):
        parser.error("Invalid thermal calibration parameters")
    if args.histogram_match_strength > 0 and args.real_style_root is None:
        parser.error("--real-style-root is required when histogram matching is enabled")
    if args.real_style_root is not None and args.output_mode != "grayscale":
        parser.error("Real-domain style calibration currently requires --output-mode grayscale")
    return args


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    args.minima_root = args.minima_root.expanduser().resolve()
    args.input_root = args.input_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.label_root is not None:
        args.label_root = args.label_root.expanduser().resolve()
    if args.instances_json is not None:
        args.instances_json = args.instances_json.expanduser().resolve()
    if args.real_style_root is not None:
        args.real_style_root = args.real_style_root.expanduser().resolve()
    data_engine = args.minima_root / "data_engine"
    if not (data_engine / "modality_engine.py").is_file():
        raise FileNotFoundError(f"MINIMA data engine not found: {data_engine}")
    if not args.input_root.is_dir():
        raise FileNotFoundError(f"Input root not found: {args.input_root}")
    if args.label_root is not None and not args.label_root.is_dir():
        raise FileNotFoundError(f"Label root not found: {args.label_root}")
    if args.instances_json is not None and not args.instances_json.is_file():
        raise FileNotFoundError(f"COCO instances JSON not found: {args.instances_json}")
    if args.real_style_root is not None and not args.real_style_root.is_dir():
        raise FileNotFoundError(f"Real thermal style root not found: {args.real_style_root}")
    if args.output_root == args.input_root or args.input_root in args.output_root.parents:
        raise ValueError("Output root must not be the input root or its child")
    if args.adapter_model_path is None:
        args.adapter_model_path = data_engine / "weights" / "stylebooth" / "step-210000"
    else:
        args.adapter_model_path = args.adapter_model_path.expanduser().resolve()
    required_weights = (
        args.adapter_model_path,
        data_engine / "weights" / "stylebooth" / "stylebooth-tb-5000-0.bin",
        data_engine / "weights" / "clip-vit-large-patch14" / "config.json",
        data_engine / "weights" / "clip-vit-large-patch14" / "tokenizer.json",
        data_engine / "weights" / "clip-vit-large-patch14" / "pytorch_model.bin",
    )
    for path in required_weights:
        if not path.exists():
            raise FileNotFoundError(f"Required MINIMA infrared weight not found: {path}")
    large_weight_files = (
        data_engine / "weights" / "stylebooth" / "stylebooth-tb-5000-0.bin",
        data_engine / "weights" / "clip-vit-large-patch14" / "pytorch_model.bin",
    )
    for path in large_weight_files:
        if path.stat().st_size < 100_000_000:
            raise IOError(
                f"MINIMA weight is empty or truncated: {path} "
                f"({path.stat().st_size} bytes)"
            )
    return data_engine, args.adapter_model_path


def discover_images(root: Path) -> list[Path]:
    images = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not images:
        raise ValueError(f"No images found under {root}")
    return images


def safe_relative_path(file_name: str) -> Path:
    relative = Path(str(file_name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe relative image path in annotation: {file_name!r}")
    return relative


def load_coco_images(
    image_root: Path,
    instances_json: Path,
) -> tuple[list[Path], dict[str, dict]]:
    with instances_json.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise ValueError(f"Invalid COCO instances JSON: {instances_json}")

    category_names = {
        int(category["id"]): str(category.get("name", category["id"]))
        for category in data.get("categories", [])
    }
    category_ids_by_image: dict[int, set[int]] = {}
    annotation_counts: dict[int, int] = {}
    for annotation in data.get("annotations", []):
        image_id = int(annotation["image_id"])
        category_id = int(annotation.get("category_id", -1))
        category_ids_by_image.setdefault(image_id, set()).add(category_id)
        annotation_counts[image_id] = annotation_counts.get(image_id, 0) + 1

    images = []
    metadata = {}
    missing = []
    for record in sorted(data["images"], key=lambda item: str(item["file_name"])):
        image_id = int(record["id"])
        relative = safe_relative_path(str(record["file_name"]))
        source = image_root / relative
        if not source.is_file():
            missing.append(relative.as_posix())
            continue
        key = relative.as_posix()
        category_ids = sorted(category_ids_by_image.get(image_id, set()))
        images.append(source.resolve())
        metadata[key] = {
            "image_id": image_id,
            "annotation_count": annotation_counts.get(image_id, 0),
            "category_ids": category_ids,
            "categories": [category_names.get(value, str(value)) for value in category_ids],
        }
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} COCO image records are missing under {image_root}; "
            f"examples: {missing[:5]}"
        )
    if not images:
        raise ValueError(f"No COCO images were loaded from {instances_json}")
    return images, metadata


def find_label(relative: Path, label_root: Path | None) -> Path | None:
    if label_root is None:
        return None
    candidates = [label_root / relative]
    candidates.extend(label_root / relative.with_suffix(ext) for ext in (".png", ".tif", ".tiff", ".bmp"))
    candidates.extend(label_root / f"{relative.stem}{ext}" for ext in (".png", ".tif", ".tiff", ".bmp"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def item_seed(global_seed: int, relative: Path) -> int:
    payload = f"{ALGORITHM}\0{global_seed}\0{relative.as_posix()}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def tensor_to_image(tensor, output_mode: str) -> Image.Image:
    array = tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    array = np.uint8(np.rint(array * 255.0))
    image = Image.fromarray(array, mode="RGB")
    return image.convert("L") if output_mode == "grayscale" else image


def pooled_reference_cdf(paths: list[Path], limit: int, seed: int) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    if len(paths) > limit:
        indices = np.sort(rng.choice(len(paths), size=limit, replace=False))
        selected = [paths[int(index)] for index in indices]
    else:
        selected = paths
    histogram = np.zeros(256, dtype=np.float64)
    for path in selected:
        with Image.open(path) as opened:
            values = np.asarray(opened.convert("L"), dtype=np.uint8)
        histogram += np.bincount(values.ravel(), minlength=256)
    if histogram.sum() <= 0:
        raise ValueError("Real thermal reference histogram is empty")
    return np.cumsum(histogram) / histogram.sum(), len(selected)


def calibrate_thermal_appearance(
    image: Image.Image,
    target_cdf: np.ndarray | None,
    histogram_strength: float,
    gamma: float,
    contrast_scale: float,
    blur_radius: float,
    resolution_scale: float,
    noise_std: float,
    seed: int,
) -> Image.Image:
    values = np.asarray(image.convert("L"), dtype=np.uint8)
    calibrated = values.astype(np.float32)
    if target_cdf is not None and histogram_strength > 0:
        source_hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
        source_cdf = np.cumsum(source_hist) / max(source_hist.sum(), 1.0)
        mapping = np.interp(source_cdf, target_cdf, np.arange(256, dtype=np.float64))
        matched = mapping[values]
        calibrated = (1.0 - histogram_strength) * calibrated + histogram_strength * matched
    if gamma != 1.0:
        calibrated = 255.0 * np.power(np.clip(calibrated / 255.0, 0, 1), gamma)
    if contrast_scale != 1.0:
        mean_intensity = float(calibrated.mean())
        calibrated = mean_intensity + contrast_scale * (calibrated - mean_intensity)
    output = Image.fromarray(np.uint8(np.clip(np.rint(calibrated), 0, 255)), mode="L")
    if resolution_scale < 1.0:
        resampling = getattr(Image, "Resampling", Image)
        original_size = output.size
        reduced_size = (
            max(8, int(round(original_size[0] * resolution_scale))),
            max(8, int(round(original_size[1] * resolution_scale))),
        )
        output = output.resize(reduced_size, resample=resampling.BILINEAR)
        output = output.resize(original_size, resample=resampling.BICUBIC)
    if blur_radius > 0:
        output = output.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        noisy = np.asarray(output, dtype=np.float32) + rng.normal(0.0, noise_std, output.size[::-1])
        output = Image.fromarray(np.uint8(np.clip(np.rint(noisy), 0, 255)), mode="L")
    return output


def save_atomic(image: Image.Image, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp{destination.suffix}")
    kwargs = {}
    if destination.suffix.lower() in {".jpg", ".jpeg"}:
        kwargs.update(quality=quality, subsampling=0, optimize=True)
    elif destination.suffix.lower() == ".webp":
        kwargs.update(quality=quality, method=6)
    elif destination.suffix.lower() in {".tif", ".tiff"}:
        kwargs.update(compression="tiff_deflate")
    try:
        image.save(temporary, **kwargs)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    data_engine, adapter_path = resolve_inputs(args)
    coco_metadata: dict[str, dict] = {}
    if args.instances_json is not None:
        images, coco_metadata = load_coco_images(args.input_root, args.instances_json)
        dataset_mode = "coco_instances"
    else:
        images = discover_images(args.input_root)
        dataset_mode = "folder_segmentation" if args.label_root else "image_folder"
    reference_cdf = None
    reference_count = 0
    if args.real_style_root is not None:
        reference_images = discover_images(args.real_style_root)
        reference_cdf, reference_count = pooled_reference_cdf(
            reference_images, args.style_reference_limit, args.seed
        )
    if args.limit is not None:
        images = images[: args.limit]
    images = [path for index, path in enumerate(images) if index % args.num_shards == args.shard_index]
    if not images:
        raise ValueError("This shard contains no images")

    missing_labels = []
    for path in images:
        relative = path.relative_to(args.input_root)
        if args.label_root is not None and find_label(relative, args.label_root) is None:
            missing_labels.append(relative.as_posix())
    if missing_labels and args.fail_missing_label:
        raise FileNotFoundError(
            f"{len(missing_labels)} images have no paired label; examples: {missing_labels[:5]}"
        )

    print(f"MINIMA data engine : {data_engine}")
    print(f"Generator version  : {ALGORITHM}")
    print(f"Generator file     : {Path(__file__).resolve()}")
    print(f"Dataset mode       : {dataset_mode}")
    print(f"Adapter            : {adapter_path}")
    print(f"Input/output       : {args.input_root} -> {args.output_root}")
    print(f"Images in shard    : {len(images)} ({args.shard_index}/{args.num_shards})")
    print(f"Guide text/image   : {args.style_guide_scale_text}/{args.style_guide_scale_image}")
    print(f"Output mode        : {args.output_mode}")
    print(f"Missing labels     : {len(missing_labels)}")
    print(
        "Style calibration  : "
        f"refs={reference_count}, hist={args.histogram_match_strength}, "
        f"gamma={args.intensity_gamma}, contrast={args.contrast_scale}, "
        f"blur={args.sensor_blur_radius}, "
        f"resolution={args.sensor_resolution_scale}, noise={args.sensor_noise_std}"
    )
    if args.dry_run:
        print("Dry run complete; official MINIMA weights were verified but no model was loaded.")
        return 0

    import torch

    original_cwd = Path.cwd()
    sys.path.insert(0, str(data_engine))
    os.chdir(data_engine)
    try:
        from tools.infrared.infrared_transfer import init_infrared_model, infrared_transfer_single

        official_args = SimpleNamespace(
            adapter_model_path=str(adapter_path),
            style_guide_scale_text=args.style_guide_scale_text,
            style_guide_scale_image=args.style_guide_scale_image,
            num_samples=1,
            big_enough_option=args.big_enough_option,
            seed=args.seed,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("MINIMA StyleBooth infrared generation requires a CUDA GPU")
        diff_infer, tuner_models = init_infrared_model(official_args, device)

        manifest_dir = args.output_root / "_manifests"
        manifest = manifest_dir / f"shard_{args.shard_index:05d}.jsonl"
        summary_path = manifest_dir / f"shard_{args.shard_index:05d}_summary.json"
        if args.overwrite and manifest.exists():
            manifest.unlink()
        counts = {
            "written": 0,
            "skipped": 0,
            "failed": 0,
            "low_alignment": 0,
            "missing_label": len(missing_labels),
        }
        failures = []
        edge_scores = []
        consecutive_failures = 0

        for source in images:
            relative = source.relative_to(args.input_root)
            destination = args.output_root / relative
            label = find_label(relative, args.label_root)
            coco = coco_metadata.get(relative.as_posix())
            if destination.is_file() and not args.overwrite:
                counts["skipped"] += 1
                continue
            try:
                with Image.open(source) as opened:
                    source_size = opened.size
                    source_rgb = opened.convert("RGB").copy()
                official_args.seed = item_seed(args.seed, relative)
                generated = infrared_transfer_single(
                    official_args,
                    str(source),
                    diff_infer,
                    tuner_models,
                    big_enough_option=bool(args.big_enough_option),
                )
                if len(generated) != 1:
                    raise RuntimeError(f"Expected one image, received tensor shape {tuple(generated.shape)}")
                output = tensor_to_image(generated[0], args.output_mode)
                if output.size != source_size:
                    raise RuntimeError(f"Output size {output.size} differs from input {source_size}")
                output = calibrate_thermal_appearance(
                    output,
                    reference_cdf,
                    args.histogram_match_strength,
                    args.intensity_gamma,
                    args.contrast_scale,
                    args.sensor_blur_radius,
                    args.sensor_resolution_scale,
                    args.sensor_noise_std,
                    official_args.seed,
                )
                edge_f1 = edge_alignment_f1(source_rgb, output, args.edge_tolerance)
                low_alignment = edge_f1 < args.min_edge_f1
                if low_alignment:
                    counts["low_alignment"] += 1
                    if args.fail_low_alignment:
                        raise RuntimeError(
                            f"edge_f1={edge_f1:.4f} below threshold {args.min_edge_f1:.4f}"
                        )
                save_atomic(output, destination, args.quality)
                counts["written"] += 1
                edge_scores.append(edge_f1)
                consecutive_failures = 0
                append_jsonl(
                    manifest,
                    {
                        "algorithm": ALGORITHM,
                        "status": "written",
                        "file_name": relative.as_posix(),
                        "rgb_path": str(source),
                        "infrared_path": str(destination),
                        "label_path": str(label) if label else None,
                        "source_instances_json": str(args.instances_json) if args.instances_json else None,
                        "image_id": coco["image_id"] if coco else None,
                        "annotation_count": coco["annotation_count"] if coco else None,
                        "category_ids": coco["category_ids"] if coco else None,
                        "categories": coco["categories"] if coco else None,
                        "size": list(source_size),
                        "seed": official_args.seed,
                        "prompt": "Convert the image to an infrared image",
                        "style_guide_scale_text": args.style_guide_scale_text,
                        "style_guide_scale_image": args.style_guide_scale_image,
                        "adapter_model_path": str(adapter_path),
                        "output_mode": args.output_mode,
                        "real_style_root": str(args.real_style_root) if args.real_style_root else None,
                        "histogram_match_strength": args.histogram_match_strength,
                        "intensity_gamma": args.intensity_gamma,
                        "contrast_scale": args.contrast_scale,
                        "sensor_blur_radius": args.sensor_blur_radius,
                        "sensor_resolution_scale": args.sensor_resolution_scale,
                        "sensor_noise_std": args.sensor_noise_std,
                        "edge_alignment_f1": edge_f1,
                        "low_alignment": low_alignment,
                    },
                )
            except Exception as exc:
                counts["failed"] += 1
                failure = {"file_name": relative.as_posix(), "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                consecutive_failures += 1
                print(f"[WARN] {failure}", file=sys.stderr, flush=True)
                append_jsonl(manifest, {"algorithm": ALGORITHM, "status": "failed", **failure})
                if consecutive_failures >= args.max_consecutive_failures:
                    print(
                        f"[ERROR] Aborting after {consecutive_failures} consecutive failures; "
                        "fix the shared model/environment error before retrying.",
                        file=sys.stderr,
                        flush=True,
                    )
                    break

        summary = {
            "algorithm": ALGORITHM,
            "dataset_mode": dataset_mode,
            "warning": "Thermal-style synthesis, not radiometric temperature measurement.",
            "minima_root": str(args.minima_root),
            "input_root": str(args.input_root),
            "label_root": str(args.label_root) if args.label_root else None,
            "instances_json": str(args.instances_json) if args.instances_json else None,
            "output_root": str(args.output_root),
            "adapter_model_path": str(adapter_path),
            "style_guide_scale_text": args.style_guide_scale_text,
            "style_guide_scale_image": args.style_guide_scale_image,
            "output_mode": args.output_mode,
            "real_style_root": str(args.real_style_root) if args.real_style_root else None,
            "style_reference_count": reference_count,
            "histogram_match_strength": args.histogram_match_strength,
            "intensity_gamma": args.intensity_gamma,
            "contrast_scale": args.contrast_scale,
            "sensor_blur_radius": args.sensor_blur_radius,
            "sensor_resolution_scale": args.sensor_resolution_scale,
            "sensor_noise_std": args.sensor_noise_std,
            "seed": args.seed,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "counts": counts,
            "min_edge_f1": args.min_edge_f1,
            "edge_tolerance": args.edge_tolerance,
            "edge_alignment_f1_mean": float(np.mean(edge_scores)) if edge_scores else None,
            "edge_alignment_f1_min": float(np.min(edge_scores)) if edge_scores else None,
            "failures": failures[:100],
            "manifest": str(manifest),
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 1 if counts["failed"] else 0
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    raise SystemExit(main())
