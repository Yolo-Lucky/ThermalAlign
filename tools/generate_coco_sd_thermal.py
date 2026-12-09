#!/usr/bin/env python3
"""Generate paired RGB/thermal-style segmentation data with SD img2img.

Two input layouts are supported: COCO JSON annotations, or a generic semantic
segmentation folder such as FMB ``Visible`` + ``Label_TrainID``.  For each RGB
image I_r, the RGB image is used as the img2img structural condition and a
thermal-oriented prompt supplies the modality style.  Original file names and
final image dimensions are preserved.  In folder mode, the classes present in
the TrainID mask form T_i and the original mask is recorded as Y_i.

This is thermal-style synthesis, not a physical temperature estimator.  A
thermal-finetuned checkpoint or LoRA is strongly recommended over generic SD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFilter


ALGORITHM_VERSION = "sd-img2img-thermal-v2"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

THERMAL_PROMPTS = {
    "white_hot": (
        "long-wave infrared thermal camera image, white-hot monochrome thermography, "
        "intensity-dominated heat response, weakened visible-light textures, smooth "
        "thermal diffusion, strong foreground-background thermal contrast, realistic "
        "thermal sensor appearance"
    ),
    "black_hot": (
        "long-wave infrared thermal camera image, black-hot monochrome thermography, "
        "intensity-dominated heat response, weakened visible-light textures, smooth "
        "thermal diffusion, strong foreground-background thermal contrast, realistic "
        "thermal sensor appearance"
    ),
    "grayscale": (
        "realistic grayscale long-wave infrared thermal image, intensity-based thermal "
        "responses, reduced surface textures, clear thermal silhouettes, strong target "
        "and background temperature contrast, thermal camera sensor rendering"
    ),
}

DEFAULT_NEGATIVE_PROMPT = (
    "visible-light color photograph, colorful RGB appearance, unchanged natural colors, "
    "cartoon, painting, text, watermark, logo, duplicated object, extra object, missing "
    "object, deformed geometry, changed layout, shifted boundary, distorted silhouette, "
    "extreme blur, low quality"
)


@dataclass(frozen=True)
class CocoItem:
    image_id: int | None
    file_name: str
    captions: tuple[str, ...]
    categories: tuple[str, ...]
    label_file: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paired thermal-style images with Stable Diffusion img2img."
    )
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--model",
        required=True,
        help="Local Diffusers model directory or Hugging Face model id.",
    )
    parser.add_argument("--captions-json", type=Path, default=None)
    parser.add_argument("--instances-json", type=Path, default=None)
    parser.add_argument(
        "--label-root",
        type=Path,
        default=None,
        help="Folder-mode TrainID label root, for example FMB/train/Label_TrainID.",
    )
    parser.add_argument(
        "--class-file",
        type=Path,
        default=None,
        help="Folder-mode class names in TrainID order (JSON or one name per line).",
    )
    parser.add_argument("--label-ignore-index", type=int, default=255)
    parser.add_argument("--lora-path", type=Path, default=None)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument(
        "--style",
        choices=("white_hot", "black_hot", "grayscale", "mixed"),
        default="grayscale",
    )
    parser.add_argument(
        "--output-mode",
        choices=("rgb", "grayscale"),
        default="rgb",
        help="Saved image mode; use grayscale to match FMB infrared file statistics.",
    )
    parser.add_argument(
        "--prompt-prefix",
        default="",
        help="Optional checkpoint-specific trigger words placed before the thermal prompt.",
    )
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--strength", type=float, default=0.45)
    parser.add_argument("--guidance-scale", type=float, default=6.5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--scheduler", choices=("model_default", "dpmpp"), default="dpmpp")
    parser.add_argument("--enable-xformers", action="store_true")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--min-edge-f1", type=float, default=0.25)
    parser.add_argument("--edge-tolerance", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-strength-decay", type=float, default=0.82)
    parser.add_argument(
        "--fail-low-alignment",
        action="store_true",
        help="Do not save an output that remains below --min-edge-f1 after retries.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    coco_mode = args.captions_json is not None or args.instances_json is not None
    folder_mode = args.label_root is not None or args.class_file is not None
    if not coco_mode and not folder_mode:
        parser.error(
            "Use COCO mode (--captions-json/--instances-json) or folder segmentation "
            "mode (--label-root and --class-file)"
        )
    if coco_mode and folder_mode:
        parser.error("COCO JSON mode and folder segmentation mode cannot be mixed")
    if folder_mode and (args.label_root is None or args.class_file is None):
        parser.error("Folder mode requires both --label-root and --class-file")
    if not (0.0 < args.strength < 1.0):
        parser.error("--strength must be in (0,1)")
    if args.guidance_scale <= 0 or args.steps <= 0:
        parser.error("--guidance-scale and --steps must be positive")
    if args.max_side < 256 or args.max_side % 8 != 0:
        parser.error("--max-side must be >=256 and divisible by 8")
    if not (0.0 <= args.min_edge_f1 <= 1.0):
        parser.error("--min-edge-f1 must be in [0,1]")
    if not (0 <= args.edge_tolerance <= 10):
        parser.error("--edge-tolerance must be in [0,10]")
    if args.max_retries < 0 or not (0.0 < args.retry_strength_decay <= 1.0):
        parser.error("invalid retry settings")
    if args.num_shards <= 0 or not (0 <= args.shard_index < args.num_shards):
        parser.error("require 0 <= shard-index < num-shards")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not (1 <= args.quality <= 100):
        parser.error("--quality must be in [1,100]")
    return args


def safe_relative_path(file_name: str) -> Path:
    path = Path(str(file_name).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe relative file name: {file_name!r}")
    return path


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise ValueError(f"COCO JSON must contain images[]: {path}")
    return data


def load_coco_items(
    captions_json: Path | None,
    instances_json: Path | None,
) -> list[CocoItem]:
    image_records: dict[int, str] = {}
    captions: dict[int, list[str]] = defaultdict(list)
    categories_by_image: dict[int, set[str]] = defaultdict(set)

    if captions_json is not None:
        data = read_json(captions_json)
        for image in data["images"]:
            image_records[int(image["id"])] = str(image["file_name"])
        for annotation in data.get("annotations", []):
            text = str(annotation.get("caption", "")).strip()
            if text:
                captions[int(annotation["image_id"])].append(text)

    if instances_json is not None:
        data = read_json(instances_json)
        for image in data["images"]:
            image_id = int(image["id"])
            file_name = str(image["file_name"])
            previous = image_records.get(image_id)
            if previous is not None and previous != file_name:
                raise ValueError(f"Conflicting file_name for image_id={image_id}")
            image_records[image_id] = file_name
        category_names = {
            int(category["id"]): str(category["name"]).strip()
            for category in data.get("categories", [])
        }
        for annotation in data.get("annotations", []):
            name = category_names.get(int(annotation.get("category_id", -1)), "")
            if name:
                categories_by_image[int(annotation["image_id"])].add(name)

    items = []
    for image_id, file_name in sorted(image_records.items(), key=lambda item: item[1]):
        safe_relative_path(file_name)
        items.append(
            CocoItem(
                image_id=image_id,
                file_name=file_name,
                captions=tuple(captions.get(image_id, [])),
                categories=tuple(sorted(categories_by_image.get(image_id, set()))),
                label_file=None,
            )
        )
    if not items:
        raise ValueError("No COCO image records were loaded")
    return items


def load_class_names(path: Path) -> list[str]:
    if path.suffix.lower() in {".txt", ".names"}:
        names = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        data = read_json_any(path)
        source = data
        if isinstance(data, dict):
            for key in ("classes", "class_names", "categories", "labels"):
                if key in data:
                    source = data[key]
                    break
        if isinstance(source, dict):
            def sort_key(value: str):
                try:
                    return (0, int(value))
                except Exception:
                    return (1, value)

            names = []
            for key in sorted(source, key=sort_key):
                item = source[key]
                if isinstance(item, str):
                    name = item.strip()
                elif isinstance(item, dict):
                    name = str(
                        item.get("name", item.get("class_name", item.get("label", "")))
                    ).strip()
                else:
                    name = str(item).strip()
                if name:
                    names.append(name)
        elif isinstance(source, list):
            if source and all(isinstance(item, dict) and "id" in item for item in source):
                source = sorted(source, key=lambda item: int(item["id"]))
            names = []
            for item in source:
                if isinstance(item, str):
                    name = item.strip()
                elif isinstance(item, dict):
                    name = str(
                        item.get("name", item.get("class_name", item.get("label", "")))
                    ).strip()
                else:
                    name = ""
                if name:
                    names.append(name)
        else:
            raise ValueError(f"Unsupported class file structure: {path}")
    if not names:
        raise ValueError(f"No class names found in {path}")
    return names


def read_json_any(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def discover_folder_images(root: Path) -> list[Path]:
    images = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.as_posix(),
    )
    if not images:
        raise ValueError(f"No input images found under {root}")
    return images


def find_label_for_image(image_path: Path, image_root: Path, label_root: Path) -> Path | None:
    relative = image_path.relative_to(image_root)
    candidates = [label_root / relative]
    for extension in (".png", ".tif", ".tiff", ".bmp", ".jpg"):
        candidates.append(label_root / relative.with_suffix(extension))
        candidates.append(label_root / f"{relative.stem}{extension}")
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


def categories_from_trainid_mask(
    label_path: Path,
    class_names: list[str],
    ignore_index: int,
) -> tuple[str, ...]:
    array = np.asarray(Image.open(label_path))
    if array.ndim == 3 and array.shape[2] >= 3:
        if np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(
            array[..., 0], array[..., 2]
        ):
            array = array[..., 0]
        else:
            raise ValueError(f"Label must be a TrainID mask, not RGB colors: {label_path}")
    if array.ndim != 2:
        raise ValueError(f"Label must be 2D: {label_path}, shape={array.shape}")
    identifiers = sorted(
        int(value)
        for value in np.unique(array)
        if int(value) != ignore_index
    )
    invalid = [value for value in identifiers if value < 0 or value >= len(class_names)]
    if invalid:
        raise ValueError(
            f"TrainID values outside class-file range in {label_path}: {invalid[:20]}"
        )
    return tuple(class_names[value] for value in identifiers)


def load_folder_items(
    image_root: Path,
    label_root: Path,
    class_file: Path,
    ignore_index: int,
) -> list[CocoItem]:
    class_names = load_class_names(class_file)
    items = []
    missing_labels = []
    for image_path in discover_folder_images(image_root):
        label_path = find_label_for_image(image_path, image_root, label_root)
        if label_path is None:
            missing_labels.append(str(image_path))
            continue
        relative_image = image_path.relative_to(image_root).as_posix()
        relative_label = label_path.relative_to(label_root).as_posix()
        items.append(
            CocoItem(
                image_id=None,
                file_name=relative_image,
                captions=(),
                categories=categories_from_trainid_mask(
                    label_path, class_names, ignore_index
                ),
                label_file=relative_label,
            )
        )
    if missing_labels:
        raise FileNotFoundError(
            f"{len(missing_labels)} input images have no TrainID label; examples: "
            f"{missing_labels[:5]}"
        )
    if not items:
        raise ValueError("No folder-mode RGB/label pairs were found")
    return items


def seed_for_item(global_seed: int, file_name: str) -> int:
    payload = f"{ALGORITHM_VERSION}\0{global_seed}\0{file_name}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def choose_style(requested: str, seed: int) -> str:
    if requested != "mixed":
        return requested
    return ("white_hot", "black_hot", "grayscale")[seed % 3]


def build_prompt(item: CocoItem, args: argparse.Namespace, seed: int) -> tuple[str, str, str]:
    style = choose_style(args.style, seed)
    caption = ""
    if item.captions:
        caption = item.captions[seed % len(item.captions)].strip().rstrip(".")
    semantic = caption
    if not semantic and item.categories:
        semantic = "scene containing " + ", ".join(item.categories)
    if not semantic:
        semantic = "the same scene and objects as the input image"
    pieces = [args.prompt_prefix.strip(), semantic, THERMAL_PROMPTS[style]]
    prompt = ", ".join(piece for piece in pieces if piece)
    return prompt, caption, style


def multiple_of_eight(value: float, minimum: int = 64) -> int:
    return max(minimum, int(round(value / 8.0)) * 8)


def prepare_init_image(image: Image.Image, max_side: int) -> tuple[Image.Image, tuple[int, int]]:
    image = image.convert("RGB")
    original_size = image.size
    width, height = original_size
    scale = min(1.0, max_side / float(max(width, height)))
    target_width = multiple_of_eight(width * scale)
    target_height = multiple_of_eight(height * scale)
    resampling = getattr(Image, "Resampling", Image)
    if (target_width, target_height) != image.size:
        image = image.resize((target_width, target_height), resample=resampling.LANCZOS)
    return image, original_size


def edge_map(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    gy, gx = np.gradient(gray)
    magnitude = np.sqrt(gx * gx + gy * gy)
    nonzero = magnitude[magnitude > 0]
    if nonzero.size == 0:
        return np.zeros(gray.shape, dtype=bool)
    threshold = float(np.percentile(nonzero, 82.0))
    return magnitude >= max(threshold, 1e-4)


def dilate_boolean(mask: np.ndarray, tolerance: int) -> np.ndarray:
    if tolerance <= 0:
        return mask
    size = 2 * tolerance + 1
    image = Image.fromarray(np.uint8(mask) * 255, mode="L")
    return np.asarray(image.filter(ImageFilter.MaxFilter(size))) > 0


def edge_alignment_f1(source: Image.Image, generated: Image.Image, tolerance: int) -> float:
    source_edges = edge_map(source)
    generated_edges = edge_map(generated)
    source_count = int(source_edges.sum())
    generated_count = int(generated_edges.sum())
    if source_count == 0 or generated_count == 0:
        return 0.0
    source_dilated = dilate_boolean(source_edges, tolerance)
    generated_dilated = dilate_boolean(generated_edges, tolerance)
    precision = float((generated_edges & source_dilated).sum() / generated_count)
    recall = float((source_edges & generated_dilated).sum() / source_count)
    return 2.0 * precision * recall / max(precision + recall, 1e-12)


def build_pipeline(args: argparse.Namespace):
    try:
        import torch
        from diffusers import AutoPipelineForImage2Image, DPMSolverMultistepScheduler
    except ImportError as exc:
        raise ImportError(
            "Stable Diffusion generation requires torch, diffusers, accelerate and safetensors."
        ) from exc

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    pipeline = AutoPipelineForImage2Image.from_pretrained(
        args.model,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    )
    if args.scheduler == "dpmpp":
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            pipeline.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
    if args.lora_path is not None:
        if args.lora_path.is_file():
            pipeline.load_lora_weights(
                str(args.lora_path.parent), weight_name=args.lora_path.name
            )
        else:
            pipeline.load_lora_weights(str(args.lora_path))
        if hasattr(pipeline, "fuse_lora"):
            pipeline.fuse_lora(lora_scale=args.lora_scale)
    if args.enable_xformers:
        pipeline.enable_xformers_memory_efficient_attention()
    if args.cpu_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline, torch


def save_image_atomic(image: Image.Image, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp{destination.suffix}"
    )
    kwargs: dict[str, Any] = {}
    suffix = destination.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        kwargs.update(quality=quality, subsampling=0, optimize=True)
    elif suffix == ".webp":
        kwargs.update(quality=quality, method=6)
    elif suffix in {".tif", ".tiff"}:
        kwargs.update(compression="tiff_deflate")
    try:
        image.save(temporary, **kwargs)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def progress(iterator: Iterable, total: int):
    try:
        from tqdm import tqdm

        return tqdm(iterator, total=total, unit="image", dynamic_ncols=True)
    except ImportError:
        return iterator


def main() -> int:
    args = parse_args()
    args.image_root = args.image_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.captions_json is not None:
        args.captions_json = args.captions_json.expanduser().resolve()
    if args.instances_json is not None:
        args.instances_json = args.instances_json.expanduser().resolve()
    if args.label_root is not None:
        args.label_root = args.label_root.expanduser().resolve()
    if args.class_file is not None:
        args.class_file = args.class_file.expanduser().resolve()
    if args.lora_path is not None:
        args.lora_path = args.lora_path.expanduser().resolve()

    if not args.image_root.is_dir():
        raise FileNotFoundError(f"Image root not found: {args.image_root}")
    for path in (args.captions_json, args.instances_json):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"COCO JSON not found: {path}")
    if args.label_root is not None and not args.label_root.is_dir():
        raise FileNotFoundError(f"Label root not found: {args.label_root}")
    if args.class_file is not None and not args.class_file.is_file():
        raise FileNotFoundError(f"Class file not found: {args.class_file}")
    if args.lora_path is not None and not args.lora_path.exists():
        raise FileNotFoundError(f"LoRA path not found: {args.lora_path}")
    if args.output_root == args.image_root or args.image_root in args.output_root.parents:
        raise ValueError("--output-root must not be the image root or its child")

    folder_mode = args.label_root is not None
    if folder_mode:
        items = load_folder_items(
            args.image_root,
            args.label_root,
            args.class_file,
            args.label_ignore_index,
        )
        dataset_mode = "folder_semantic_segmentation"
    else:
        items = load_coco_items(args.captions_json, args.instances_json)
        dataset_mode = "coco"
    missing = [
        item.file_name
        for item in items
        if not (args.image_root / safe_relative_path(item.file_name)).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} input images are missing; examples: {missing[:5]}"
        )
    if args.limit is not None:
        items = items[:args.limit]
    items = [
        item for index, item in enumerate(items) if index % args.num_shards == args.shard_index
    ]
    if not items:
        raise ValueError("This shard contains no images")

    print(f"Dataset mode    : {dataset_mode}")
    print(f"Images in shard : {len(items)}")
    print(f"Shard           : {args.shard_index}/{args.num_shards}")
    print(f"Model           : {args.model}")
    print(f"Style/strength  : {args.style} / {args.strength}")
    print(f"Steps/CFG       : {args.steps} / {args.guidance_scale}")
    print(f"Output          : {args.output_root}")
    preview_prompt, _, preview_style = build_prompt(
        items[0], args, seed_for_item(args.seed, items[0].file_name)
    )
    print(f"Prompt example  : [{preview_style}] {preview_prompt}")
    if args.dry_run:
        print("Dry run complete; no model was loaded and no image was written.")
        return 0

    pipeline, torch = build_pipeline(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_dir = args.output_root / "_manifests"
    manifest_path = manifest_dir / f"shard_{args.shard_index:05d}.jsonl"
    summary_path = manifest_dir / f"shard_{args.shard_index:05d}_summary.json"
    if args.overwrite and manifest_path.exists():
        manifest_path.unlink()

    counts = {"written": 0, "skipped": 0, "failed": 0, "low_alignment": 0, "nsfw": 0}
    edge_scores = []
    failures = []
    resampling = getattr(Image, "Resampling", Image)

    for item in progress(items, len(items)):
        relative = safe_relative_path(item.file_name)
        source_path = args.image_root / relative
        destination = args.output_root / relative
        item_seed = seed_for_item(args.seed, item.file_name)
        prompt, caption, style = build_prompt(item, args, item_seed)
        if destination.is_file() and not args.overwrite:
            counts["skipped"] += 1
            continue

        try:
            with Image.open(source_path) as source_file:
                source = source_file.convert("RGB").copy()
            init_image, original_size = prepare_init_image(source, args.max_side)
            best_image = None
            best_edge_f1 = -1.0
            best_strength = args.strength
            best_attempt = 0
            nsfw_detected = False

            for attempt in range(args.max_retries + 1):
                current_strength = max(
                    0.12, args.strength * (args.retry_strength_decay ** attempt)
                )
                generator = torch.Generator(device=args.device).manual_seed(
                    (item_seed + attempt) % (2**63 - 1)
                )
                result = pipeline(
                    prompt=prompt,
                    negative_prompt=args.negative_prompt,
                    image=init_image,
                    strength=current_strength,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.steps,
                    generator=generator,
                )
                nsfw_flags = getattr(result, "nsfw_content_detected", None)
                if nsfw_flags and bool(nsfw_flags[0]):
                    nsfw_detected = True
                    break
                generated = result.images[0].convert("RGB")
                if generated.size != original_size:
                    generated = generated.resize(original_size, resample=resampling.BICUBIC)
                if args.output_mode == "grayscale":
                    generated = generated.convert("L")
                score = edge_alignment_f1(source, generated, args.edge_tolerance)
                if score > best_edge_f1:
                    best_image = generated
                    best_edge_f1 = score
                    best_strength = current_strength
                    best_attempt = attempt
                if score >= args.min_edge_f1:
                    break

            if nsfw_detected:
                counts["nsfw"] += 1
                append_jsonl(
                    manifest_path,
                    {"file_name": item.file_name, "image_id": item.image_id, "status": "nsfw"},
                )
                continue
            if best_image is None:
                raise RuntimeError("Diffusion pipeline returned no usable image")
            low_alignment = best_edge_f1 < args.min_edge_f1
            if low_alignment:
                counts["low_alignment"] += 1
                if args.fail_low_alignment:
                    raise RuntimeError(
                        f"edge_f1={best_edge_f1:.4f} below {args.min_edge_f1:.4f}"
                    )

            save_image_atomic(best_image, destination, args.quality)
            counts["written"] += 1
            edge_scores.append(best_edge_f1)
            append_jsonl(
                manifest_path,
                {
                    "algorithm_version": ALGORITHM_VERSION,
                    "status": "written_low_alignment" if low_alignment else "written",
                    "image_id": item.image_id,
                    "file_name": item.file_name,
                    "rgb_path": str(source_path),
                    "thermal_path": str(destination),
                    "label_path": (
                        str(args.label_root / safe_relative_path(item.label_file))
                        if item.label_file and args.label_root
                        else None
                    ),
                    "label_file": item.label_file,
                    "original_size": list(original_size),
                    "generation_size": list(init_image.size),
                    "caption": caption,
                    "categories": list(item.categories),
                    "prompt": prompt,
                    "negative_prompt": args.negative_prompt,
                    "style": style,
                    "output_mode": args.output_mode,
                    "seed": item_seed,
                    "strength": best_strength,
                    "guidance_scale": args.guidance_scale,
                    "steps": args.steps,
                    "attempt": best_attempt,
                    "edge_alignment_f1": best_edge_f1,
                    "source_instances_json": str(args.instances_json) if args.instances_json else None,
                    "source_captions_json": str(args.captions_json) if args.captions_json else None,
                    "source_class_file": str(args.class_file) if args.class_file else None,
                    "label_ignore_index": args.label_ignore_index if folder_mode else None,
                },
            )
        except Exception as exc:
            counts["failed"] += 1
            error = f"{type(exc).__name__}: {exc}"
            failures.append({"file_name": item.file_name, "error": error})
            print(f"[WARN] {item.file_name}: {error}", file=sys.stderr, flush=True)
            append_jsonl(
                manifest_path,
                {"file_name": item.file_name, "image_id": item.image_id, "status": "failed", "error": error},
            )

    summary = {
        "dataset_type": "rgb_thermal_text_segmentation_sd_img2img",
        "dataset_mode": dataset_mode,
        "algorithm_version": ALGORITHM_VERSION,
        "warning": "Synthetic thermal appearance only; not physical temperature measurements.",
        "image_root": str(args.image_root),
        "output_root": str(args.output_root),
        "captions_json": str(args.captions_json) if args.captions_json else None,
        "instances_json": str(args.instances_json) if args.instances_json else None,
        "label_root": str(args.label_root) if args.label_root else None,
        "class_file": str(args.class_file) if args.class_file else None,
        "label_ignore_index": args.label_ignore_index if folder_mode else None,
        "model": args.model,
        "lora_path": str(args.lora_path) if args.lora_path else None,
        "style": args.style,
        "output_mode": args.output_mode,
        "base_strength": args.strength,
        "guidance_scale": args.guidance_scale,
        "steps": args.steps,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "counts": counts,
        "edge_alignment_f1_mean": float(np.mean(edge_scores)) if edge_scores else None,
        "edge_alignment_f1_min": float(np.min(edge_scores)) if edge_scores else None,
        "failures": failures[:100],
        "manifest_jsonl": str(manifest_path),
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
