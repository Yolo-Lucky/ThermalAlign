#!/usr/bin/env python3
"""Generate a paired pseudo-thermal image set from COCO RGB images.

The conversion is deliberately photometric only.  File names, image sizes and
pixel coordinates are preserved so that the original COCO annotations and the
RGB images remain aligned with the generated images.

These images imitate thermal-camera appearance; they are not measurements of
temperature and should not be presented as real infrared observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageFilter


ALGORITHM_VERSION = "2.0"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_STYLES = ("white_hot", "black_hot", "ironbow", "arctic")
THERMAL_PROFILES = ("mild", "balanced", "strong")


@dataclass(frozen=True)
class ThermalParams:
    profile: str
    style: str
    strength: float
    gamma: float
    blur_radius: float
    diffusion_radius: float
    diffusion_mix: float
    low_frequency_std: float
    local_contrast: float
    bloom_radius: float
    bloom_strength: float
    noise_std: float
    fixed_pattern_std: float
    vignette: float
    bad_pixel_rate: float
    quantization_levels: int
    invert_scene: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a deterministic, randomly styled pseudo-thermal counterpart "
            "for every COCO RGB image."
        )
    )
    parser.add_argument("--image-root", type=Path, required=True, help="COCO RGB image directory.")
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output thermal directory. Relative file names are preserved.",
    )
    parser.add_argument(
        "--annotation-file",
        type=Path,
        default=None,
        help=(
            "Optional COCO JSON. When set, only images[].file_name entries are processed; "
            "the annotation coordinates are unchanged."
        ),
    )
    parser.add_argument("--seed", type=int, default=2026, help="Global random seed (default: 2026).")
    parser.add_argument(
        "--profile",
        choices=THERMAL_PROFILES,
        default="strong",
        help=(
            "Thermal synthesis profile. 'strong' adds more low-frequency temperature "
            "variation, diffusion, bloom and sensor artifacts (default: strong)."
        ),
    )
    parser.add_argument(
        "--styles",
        nargs="+",
        choices=DEFAULT_STYLES,
        default=list(DEFAULT_STYLES),
        help="Thermal palettes sampled independently for each image.",
    )
    parser.add_argument(
        "--strength-range",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        default=(0.65, 1.0),
        help="Enhancement strength range in [0, 1] (default: 0.65 1.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes; 0 chooses min(CPU count, 8).",
    )
    parser.add_argument(
        "--quality", type=int, default=95, help="JPEG/WebP quality (default: 95)."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Regenerate files that already exist."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Process only the first N images (for testing)."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print the plan without writing."
    )
    args = parser.parse_args()

    low, high = args.strength_range
    if not (0.0 <= low <= high <= 1.0):
        parser.error("--strength-range must satisfy 0 <= MIN <= MAX <= 1")
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    if not (1 <= args.quality <= 100):
        parser.error("--quality must be in [1, 100]")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def _safe_relative_path(file_name: str) -> Path:
    """Return a normalized relative path and reject traversal/absolute paths."""
    normalized = file_name.replace("\\", "/")
    path = Path(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe COCO file_name: {file_name!r}")
    return path


def discover_images(image_root: Path, annotation_file: Path | None) -> list[Path]:
    if annotation_file is not None:
        with annotation_file.open("r", encoding="utf-8") as handle:
            coco = json.load(handle)
        images = coco.get("images")
        if not isinstance(images, list):
            raise ValueError(f"COCO JSON has no images list: {annotation_file}")
        relative_paths = [_safe_relative_path(item["file_name"]) for item in images]
    else:
        relative_paths = [
            path.relative_to(image_root)
            for path in image_root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

    # COCO JSON order is stable; directory traversal order is not guaranteed.
    relative_paths = sorted(set(relative_paths), key=lambda path: path.as_posix())
    missing = [path for path in relative_paths if not (image_root / path).is_file()]
    if missing:
        examples = ", ".join(path.as_posix() for path in missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} referenced image(s) are absent under {image_root}. "
            f"Examples: {examples}"
        )
    if not relative_paths:
        raise ValueError(f"No supported images found under {image_root}")
    return relative_paths


def seed_for_image(global_seed: int, relative_path: Path) -> int:
    payload = f"{ALGORITHM_VERSION}\0{global_seed}\0{relative_path.as_posix()}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def sample_params(
    global_seed: int,
    relative_path: Path,
    styles: Sequence[str],
    strength_range: Sequence[float],
    profile: str = "strong",
) -> tuple[np.random.Generator, ThermalParams]:
    rng = np.random.default_rng(seed_for_image(global_seed, relative_path))
    strength = float(rng.uniform(strength_range[0], strength_range[1]))
    profile_scale = {"mild": 0.55, "balanced": 0.90, "strong": 1.25}[profile]
    effective = min(1.35, strength * profile_scale)
    inversion_probability = {"mild": 0.0, "balanced": 0.02, "strong": 0.04}[profile]
    quantization_choices = {
        "mild": (256, 256, 192),
        "balanced": (192, 160, 128),
        "strong": (160, 128, 96),
    }[profile]
    params = ThermalParams(
        profile=profile,
        style=str(styles[int(rng.integers(0, len(styles)))]),
        strength=strength,
        gamma=float(rng.uniform(max(0.58, 1.0 - 0.30 * effective), 1.0 + 0.38 * effective)),
        blur_radius=float(rng.uniform(0.15, 1.25) * effective),
        diffusion_radius=float(rng.uniform(2.0, 8.0) * effective),
        diffusion_mix=float(rng.uniform(0.18, 0.48) * min(1.0, effective)),
        low_frequency_std=float(rng.uniform(0.035, 0.12) * effective),
        local_contrast=float(rng.uniform(0.06, 0.22) * effective),
        bloom_radius=float(rng.uniform(2.5, 8.0) * effective),
        bloom_strength=float(rng.uniform(0.05, 0.22) * effective),
        noise_std=float(rng.uniform(0.006, 0.026) * effective),
        fixed_pattern_std=float(rng.uniform(0.004, 0.022) * effective),
        vignette=float(rng.uniform(0.04, 0.24) * effective),
        bad_pixel_rate=float(rng.uniform(0.0, 4.0e-5) * effective),
        quantization_levels=int(
            quantization_choices[int(rng.integers(0, len(quantization_choices)))]
        ),
        invert_scene=bool(rng.random() < inversion_probability),
    )
    return rng, params


def _blur_gray(gray: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.02:
        return gray.astype(np.float32, copy=True)
    image = Image.fromarray(
        np.uint8(np.clip(gray * 255.0 + 0.5, 0, 255)), mode="L"
    )
    image = image.filter(ImageFilter.GaussianBlur(float(radius)))
    return np.asarray(image, dtype=np.float32) / 255.0


def _smooth_random_field(
    rng: np.random.Generator,
    height: int,
    width: int,
) -> np.ndarray:
    """Create a zero-mean, unit-variance low-frequency sensor/temperature field."""
    coarse_h = max(3, int(np.ceil(height / 96.0)) + 1)
    coarse_w = max(3, int(np.ceil(width / 96.0)) + 1)
    coarse = rng.normal(0.0, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
    c_min = float(coarse.min())
    c_max = float(coarse.max())
    scaled = (coarse - c_min) / max(c_max - c_min, 1e-6)
    field_image = Image.fromarray(np.uint8(scaled * 255.0 + 0.5), mode="L")
    resampling = getattr(Image, "Resampling", Image)
    field_image = field_image.resize((width, height), resample=resampling.BICUBIC)
    field = np.asarray(field_image, dtype=np.float32) / 255.0
    field = field - float(field.mean())
    return field / max(float(field.std()), 1e-6)


def _robust_normalize(gray: np.ndarray, strength: float) -> np.ndarray:
    low_percentile = 2.0 + 4.0 * (1.0 - strength)
    high_percentile = 98.0 - 4.0 * (1.0 - strength)
    low, high = np.percentile(gray, (low_percentile, high_percentile))
    if high - low < 1e-6:
        return np.clip(gray, 0.0, 1.0)
    stretched = np.clip((gray - low) / (high - low), 0.0, 1.0)
    return np.clip((1.0 - strength) * gray + strength * stretched, 0.0, 1.0)


def _apply_palette(gray: np.ndarray, style: str) -> np.ndarray:
    if style == "white_hot":
        return np.repeat(gray[..., None], 3, axis=2)
    if style == "black_hot":
        return np.repeat((1.0 - gray)[..., None], 3, axis=2)

    if style == "ironbow":
        positions = np.array([0.0, 0.18, 0.38, 0.62, 0.82, 1.0], dtype=np.float32)
        colors = np.array(
            [
                [0, 0, 0],
                [42, 9, 80],
                [135, 18, 72],
                [230, 57, 28],
                [255, 184, 35],
                [255, 255, 232],
            ],
            dtype=np.float32,
        ) / 255.0
    elif style == "arctic":
        positions = np.array([0.0, 0.22, 0.48, 0.72, 1.0], dtype=np.float32)
        colors = np.array(
            [
                [2, 4, 35],
                [0, 62, 125],
                [0, 190, 205],
                [188, 246, 205],
                [255, 255, 255],
            ],
            dtype=np.float32,
        ) / 255.0
    else:
        raise ValueError(f"Unknown thermal style: {style}")

    result = np.empty((*gray.shape, 3), dtype=np.float32)
    for channel in range(3):
        result[..., channel] = np.interp(gray, positions, colors[:, channel])
    return result


def pseudo_thermal(image: Image.Image, rng: np.random.Generator, params: ThermalParams) -> Image.Image:
    # Do not apply EXIF rotation: COCO coordinates refer to the stored pixel grid.
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    # RGB brightness/chroma are only weak temperature proxies. They preserve object
    # layout, while the smooth field, diffusion and bloom below create the thermal
    # camera appearance. This remains synthetic and is not a temperature estimate.
    luminance = 0.19 * rgb[..., 0] + 0.70 * rgb[..., 1] + 0.11 * rgb[..., 2]
    red_proxy = 0.65 * rgb[..., 0] + 0.20 * rgb[..., 1] + 0.15 * rgb[..., 2]
    warm_chroma = np.clip(
        rgb[..., 0] - 0.5 * (rgb[..., 1] + rgb[..., 2]),
        -0.5,
        0.5,
    )
    proxy_mix = 0.08 + 0.20 * params.strength
    base = (1.0 - proxy_mix) * luminance + proxy_mix * red_proxy
    base = base + warm_chroma * (0.05 + 0.08 * params.strength)

    # Thermal diffusion suppresses visible-light texture and lets nearby hot regions
    # spread smoothly. Retaining part of the base preserves segmentation boundaries.
    diffused = _blur_gray(base, params.diffusion_radius)
    gray = (1.0 - params.diffusion_mix) * base + params.diffusion_mix * diffused

    # Multi-scale local response retains object-level temperature differences after
    # the texture-suppressing diffusion step.
    local_background = _blur_gray(base, max(2.0, params.diffusion_radius * 1.8))
    gray = gray + params.local_contrast * (base - local_background)

    height, width = gray.shape
    temperature_field = _smooth_random_field(rng, height, width)
    gray = gray + params.low_frequency_std * temperature_field
    gray = _robust_normalize(gray, params.strength)
    gray = np.power(np.clip(gray, 0.0, 1.0), params.gamma)

    # Bright structures produce a soft halo in many thermal-camera renderings.
    hot_mask = np.clip((gray - 0.68) / 0.32, 0.0, 1.0)
    hot_bloom = _blur_gray(hot_mask, params.bloom_radius)
    gray = gray + params.bloom_strength * hot_bloom

    # A final small optical blur removes overly crisp RGB texture.
    gray = _blur_gray(np.clip(gray, 0.0, 1.0), params.blur_radius)

    # Sensor non-uniformity: row/column fixed-pattern noise plus a weak smooth gain
    # field. These are photometric effects and do not alter annotation coordinates.
    if params.fixed_pattern_std > 0.0:
        column_noise = rng.normal(0.0, params.fixed_pattern_std, size=(1, width))
        row_noise = rng.normal(0.0, params.fixed_pattern_std * 0.35, size=(height, 1))
        gain_field = 1.0 + 0.35 * params.fixed_pattern_std * temperature_field
        gray = gray * gain_field + column_noise + row_noise
    if params.vignette > 0.0:
        yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        radial = np.clip((xx * xx + yy * yy) / 2.0, 0.0, 1.0)
        gray = gray * (1.0 - params.vignette * radial)
    gray = gray + rng.normal(0.0, params.noise_std, size=gray.shape)
    gray = np.clip(gray, 0.0, 1.0)

    # Sparse hot/cold detector pixels. Keep the rate very low so the result does not
    # turn into salt-and-pepper augmentation.
    bad_pixel_count = int(round(params.bad_pixel_rate * height * width))
    if bad_pixel_count > 0:
        flat_indices = rng.choice(height * width, size=bad_pixel_count, replace=False)
        flat_gray = gray.reshape(-1)
        split = bad_pixel_count // 2
        flat_gray[flat_indices[:split]] = rng.uniform(0.92, 1.0, size=split)
        flat_gray[flat_indices[split:]] = rng.uniform(
            0.0, 0.08, size=bad_pixel_count - split
        )

    levels = max(2, int(params.quantization_levels))
    gray = np.round(gray * (levels - 1)) / float(levels - 1)
    if params.invert_scene:
        gray = 1.0 - gray

    thermal = _apply_palette(gray, params.style)
    return Image.fromarray(np.uint8(np.clip(thermal * 255.0 + 0.5, 0, 255)), mode="RGB")


def _save_image(image: Image.Image, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp{destination.suffix}"
    )
    save_kwargs: dict[str, object] = {}
    if suffix in {".jpg", ".jpeg"}:
        save_kwargs.update(quality=quality, subsampling=0, optimize=True)
    elif suffix == ".webp":
        save_kwargs.update(quality=quality, method=6)
    elif suffix in {".tif", ".tiff"}:
        save_kwargs.update(compression="tiff_deflate")
    try:
        image.save(temporary, **save_kwargs)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _process_one(
    task: tuple[
        str,
        str,
        str,
        int,
        tuple[str, ...],
        tuple[float, float],
        str,
        int,
        bool,
    ]
):
    (
        relative_name,
        image_root_string,
        output_root_string,
        seed,
        styles,
        strength_range,
        profile,
        quality,
        overwrite,
    ) = task
    relative_path = Path(relative_name)
    source = Path(image_root_string) / relative_path
    destination = Path(output_root_string) / relative_path
    if destination.is_file() and not overwrite:
        return relative_name, "skipped", None

    try:
        rng, params = sample_params(
            seed, relative_path, styles, strength_range, profile=profile
        )
        with Image.open(source) as image:
            expected_size = image.size
            thermal = pseudo_thermal(image, rng, params)
        if thermal.size != expected_size:
            raise RuntimeError(f"size changed from {expected_size} to {thermal.size}")
        _save_image(thermal, destination, quality)
        return relative_name, "written", asdict(params)
    except Exception as exc:  # continue the full dataset and summarize all failures
        return relative_name, "failed", f"{type(exc).__name__}: {exc}"


def _progress(iterator: Iterable, total: int):
    try:
        from tqdm import tqdm

        return tqdm(iterator, total=total, unit="image", dynamic_ncols=True)
    except ImportError:
        return iterator


def main() -> int:
    args = parse_args()
    image_root = args.image_root.resolve()
    output_root = args.output_root.resolve()
    annotation_file = args.annotation_file.resolve() if args.annotation_file else None

    if not image_root.is_dir():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")
    if annotation_file is not None and not annotation_file.is_file():
        raise FileNotFoundError(f"Annotation file does not exist: {annotation_file}")
    if output_root == image_root or image_root in output_root.parents:
        raise ValueError("--output-root must not be the input directory or one of its children")

    relative_paths = discover_images(image_root, annotation_file)
    if args.limit is not None:
        relative_paths = relative_paths[: args.limit]
    workers = args.workers or min(os.cpu_count() or 1, 8)

    print(f"Source images : {image_root}")
    print(f"Thermal output: {output_root}")
    print(f"Image count   : {len(relative_paths)}")
    print(f"Styles        : {', '.join(args.styles)}")
    print(f"Profile       : {args.profile}")
    print(f"Seed/workers  : {args.seed} / {workers}")
    if args.dry_run:
        print("Dry run complete; no files were written.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    tasks = (
        (
            path.as_posix(),
            str(image_root),
            str(output_root),
            args.seed,
            tuple(args.styles),
            tuple(args.strength_range),
            args.profile,
            args.quality,
            args.overwrite,
        )
        for path in relative_paths
    )

    counts = {"written": 0, "skipped": 0, "failed": 0}
    planned_style_counts = {style: 0 for style in args.styles}
    for relative_path in relative_paths:
        _, params = sample_params(
            args.seed,
            relative_path,
            tuple(args.styles),
            tuple(args.strength_range),
            profile=args.profile,
        )
        planned_style_counts[params.style] += 1
    failures: list[dict[str, str]] = []
    if workers == 1:
        results = map(_process_one, tasks)
        for relative_name, status, detail in _progress(results, len(relative_paths)):
            counts[status] += 1
            if status == "failed":
                failures.append({"file_name": relative_name, "error": detail})
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = executor.map(_process_one, tasks, chunksize=8)
            for relative_name, status, detail in _progress(results, len(relative_paths)):
                counts[status] += 1
                if status == "failed":
                    failures.append({"file_name": relative_name, "error": detail})

    manifest = {
        "dataset_type": "paired_pseudo_thermal",
        "warning": "Synthetic thermal appearance only; pixel values are not temperatures.",
        "algorithm_version": ALGORITHM_VERSION,
        "source_image_root": str(image_root),
        "source_annotation_file": str(annotation_file) if annotation_file else None,
        "output_root": str(output_root),
        "seed": args.seed,
        "profile": args.profile,
        "styles": list(args.styles),
        "strength_range": list(args.strength_range),
        "image_count": len(relative_paths),
        "counts": counts,
        "planned_style_counts": planned_style_counts,
        "failures": failures,
    }
    manifest_path = output_root / "_pseudo_thermal_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps(counts, ensure_ascii=False))
    print(f"Manifest      : {manifest_path}")
    if failures:
        print(f"Generation completed with {len(failures)} failure(s).", file=sys.stderr)
        for item in failures[:10]:
            print(f"  {item['file_name']}: {item['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
