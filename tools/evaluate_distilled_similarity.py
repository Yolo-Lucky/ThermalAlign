#!/usr/bin/env python3
"""Fair, paired comparison of image-text alignment across distilled models.

The input manifest contains one image-text pair per row.  The same image may
appear on multiple rows (for example, five COCO captions).  Every model is
evaluated on the exact same images, texts, preprocessing and retrieval
protocol.  Similarities are L2-normalized cosine scores and never include a
model-specific logit scale.

Example::

    python tools/evaluate_distilled_similarity.py \
      --manifest /data/coco/val_pairs.csv \
      --image-root /data/coco/val2017 \
      --model baseline=/weights/EVA02_CLIP_B_psz16_s8B.pt \
      --model kd=/experiments/kd/checkpoints/epoch_12.pt \
      --model ours=/experiments/ours/checkpoints/epoch_12.pt \
      --output-dir similarity_comparison

CSV/TSV manifests must have ``image`` and ``text`` columns by default.  JSONL
uses the same keys.  Relative image paths are resolved under ``--image-root``
or, if omitted, under the manifest directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from open_clip.factory import create_model, get_tokenizer  # noqa: E402
from similarity_metrics import (  # noqa: E402
    SimilarityEvaluation,
    evaluate_paired_similarity,
    paired_bootstrap_difference,
)
from vis_distill_shared import prepare_pil_for_eva  # noqa: E402


@dataclass(frozen=True)
class PairRecord:
    image: Path
    text: str


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: Path


SUMMARY_FIELDS = (
    "model",
    "checkpoint",
    "checkpoint_core_numel_coverage",
    "checkpoint_excluded_auxiliary_numel",
    "num_images",
    "num_texts",
    "positive_similarity_mean",
    "positive_similarity_std",
    "negative_similarity_mean",
    "negative_similarity_std",
    "similarity_margin",
    "i2t_hard_margin_mean",
    "t2i_hard_margin_mean",
    "i2t_recall_at_1",
    "i2t_recall_at_5",
    "i2t_recall_at_10",
    "t2i_recall_at_1",
    "t2i_recall_at_5",
    "t2i_recall_at_10",
    "i2t_mean_rank",
    "i2t_median_rank",
    "t2i_mean_rank",
    "t2i_median_rank",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Compare unscaled image-text cosine alignment and bidirectional "
            "retrieval metrics across multiple distilled checkpoints."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV, TSV, JSON, or JSONL file containing paired images and texts.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Root for relative image paths; defaults to the manifest directory.",
    )
    parser.add_argument(
        "--image-column", default="image", help="Manifest image-path field."
    )
    parser.add_argument(
        "--text-column", default="text", help="Manifest text/caption field."
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help=(
            "Randomly evaluate at most this many unique images while retaining "
            "all captions for each selected image; 0 evaluates all images."
        ),
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=CHECKPOINT",
        help="Model name and checkpoint. Repeat for every method to compare.",
    )
    parser.add_argument(
        "--primary-model",
        default=None,
        help=(
            "If set, report paired deltas as this model minus every other "
            "model. Otherwise report every unordered pair in --model order."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("similarity_comparison")
    )
    parser.add_argument("--clip-type", default="EVA02-CLIP-B-16")
    parser.add_argument(
        "--pretrained",
        default="eva",
        help=(
            "Model-family selector passed to this repository's create_model. "
            "For EVA, each checkpoint is supplied as its pretrained path."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16", "amp"),
        default="amp" if torch.cuda.is_available() else "fp32",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument(
        "--min-checkpoint-coverage",
        type=float,
        default=0.80,
        help=(
            "Minimum shape-matched non-auxiliary checkpoint parameter coverage. "
            "Set to 0 only when intentionally evaluating a partial checkpoint."
        ),
    )
    parser.add_argument(
        "--model-input-square",
        type=int,
        default=224,
        help="Letterbox side used identically for every model; use 0 to disable.",
    )
    parser.add_argument(
        "--matrix-chunk-size",
        type=int,
        default=256,
        help="Number of image rows per cosine-matrix multiplication block.",
    )
    parser.add_argument(
        "--max-matrix-gb",
        type=float,
        default=4.0,
        help="Safety limit for each float32 similarity matrix.",
    )
    parser.add_argument(
        "--keep-similarity-matrices",
        action="store_true",
        help="Keep per-model .npy matrices; otherwise remove them after scoring.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Paired bootstrap samples for method-to-method confidence intervals.",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--plot-max-points",
        type=int,
        default=20000,
        help="Maximum observations sampled per model in distribution plots.",
    )
    return parser.parse_args()


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", value.strip())
    return cleaned.strip("._") or "model"


def parse_model_specs(raw_specs: Sequence[str]) -> List[ModelSpec]:
    specs: List[ModelSpec] = []
    names = set()
    for raw in raw_specs:
        if "=" not in raw:
            raise ValueError(f"invalid --model {raw!r}; expected NAME=CHECKPOINT")
        name, checkpoint_text = raw.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"model name is empty in {raw!r}")
        if name in names:
            raise ValueError(f"duplicate model name: {name!r}")
        checkpoint = Path(checkpoint_text.strip()).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found for {name}: {checkpoint}")
        specs.append(ModelSpec(name=name, checkpoint=checkpoint))
        names.add(name)
    if len(specs) < 2:
        raise ValueError("at least two --model entries are required for comparison")
    return specs


def _load_manifest_rows(
    path: Path,
    image_column: str,
    text_column: str,
) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=delimiter))
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"JSONL line {line_number} is not an object")
                rows.append(item)
        return rows
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            # Official COCO captions JSON: map annotation.image_id to the
            # corresponding images[].file_name, so it can be used directly.
            if isinstance(data.get("images"), list) and isinstance(
                data.get("annotations"), list
            ):
                image_by_id = {
                    item.get("id"): item.get("file_name")
                    for item in data["images"]
                    if isinstance(item, dict)
                }
                coco_rows = []
                for annotation in data["annotations"]:
                    if not isinstance(annotation, dict) or "caption" not in annotation:
                        continue
                    file_name = image_by_id.get(annotation.get("image_id"))
                    if file_name:
                        coco_rows.append(
                            {
                                image_column: file_name,
                                text_column: annotation["caption"],
                            }
                        )
                if coco_rows:
                    return coco_rows
            data = data.get("pairs", data.get("data"))
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError("JSON manifest must be a list of objects or {'pairs': [...]}")
        return data
    raise ValueError(f"unsupported manifest extension: {suffix}")


def load_pairs(
    manifest: Path,
    image_root: Path | None,
    image_column: str,
    text_column: str,
) -> List[PairRecord]:
    manifest = manifest.expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest}")
    root = (
        image_root.expanduser().resolve()
        if image_root is not None
        else manifest.parent
    )
    rows = _load_manifest_rows(manifest, image_column, text_column)
    pairs: List[PairRecord] = []
    errors: List[str] = []
    for row_number, row in enumerate(rows, start=2):
        image_text = str(row.get(image_column, "")).strip()
        caption = str(row.get(text_column, "")).strip()
        if not image_text or not caption:
            errors.append(
                f"row {row_number}: missing {image_column!r} or {text_column!r}"
            )
            continue
        image = Path(image_text).expanduser()
        if not image.is_absolute():
            image = root / image
        image = image.resolve()
        if not image.is_file():
            errors.append(f"row {row_number}: image not found: {image}")
            continue
        pairs.append(PairRecord(image=image, text=caption))
    if errors:
        preview = "\n".join(errors[:20])
        suffix = "" if len(errors) <= 20 else f"\n... and {len(errors) - 20} more"
        raise ValueError(f"manifest validation failed:\n{preview}{suffix}")
    unique_images = {pair.image for pair in pairs}
    if len(unique_images) < 2 or len(pairs) < 2:
        raise ValueError("manifest must contain at least two distinct images and texts")
    return pairs


def index_pairs(
    pairs: Sequence[PairRecord],
) -> Tuple[List[Path], List[str], np.ndarray]:
    image_to_index: Dict[Path, int] = {}
    images: List[Path] = []
    texts: List[str] = []
    text_to_image: List[int] = []
    for pair in pairs:
        if pair.image not in image_to_index:
            image_to_index[pair.image] = len(images)
            images.append(pair.image)
        texts.append(pair.text)
        text_to_image.append(image_to_index[pair.image])
    return images, texts, np.asarray(text_to_image, dtype=np.int64)


def subsample_pairs_by_image(
    pairs: Sequence[PairRecord],
    *,
    max_images: int,
    seed: int,
) -> List[PairRecord]:
    """Select unique images once and retain every caption for those images."""

    if max_images < 0:
        raise ValueError("--max-images must be non-negative")
    unique_images = list(dict.fromkeys(pair.image for pair in pairs))
    if max_images == 0 or max_images >= len(unique_images):
        return list(pairs)
    if max_images < 2:
        raise ValueError("--max-images must be 0 or at least 2")
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        len(unique_images),
        size=max_images,
        replace=False,
    )
    selected = {unique_images[int(index)] for index in selected_indices}
    return [pair for pair in pairs if pair.image in selected]


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    if precision in {"amp", "fp16"}:
        return torch.cuda.amp.autocast(dtype=torch.float16)
    if precision == "bf16":
        return torch.cuda.amp.autocast(dtype=torch.bfloat16)
    return nullcontext()


def load_model_and_tokenizer(
    spec: ModelSpec,
    *,
    clip_type: str,
    pretrained: str,
    device: torch.device,
    precision: str,
    min_checkpoint_coverage: float,
):
    print(f"[INFO] Loading {spec.name}: {spec.checkpoint}", file=sys.stderr)
    model = create_model(
        model_name=clip_type,
        pretrained=pretrained,
        device=device,
        precision=precision,
        output_dict=True,
        cache_dir=str(spec.checkpoint),
    )
    model.eval().to(device)
    coverage = verify_checkpoint_coverage(
        model,
        spec.checkpoint,
        minimum=min_checkpoint_coverage,
    )
    tokenizer = get_tokenizer(model_name=clip_type)
    return model, tokenizer, coverage


def _checkpoint_state_dict(payload: Any) -> Dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint payload is not a mapping: {type(payload)}")
    for key in ("state_dict", "model", "module"):
        candidate = payload.get(key)
        if isinstance(candidate, dict) and candidate:
            payload = candidate
            break
    return {
        str(key): value
        for key, value in payload.items()
        if torch.is_tensor(value)
    }


def verify_checkpoint_coverage(
    model,
    checkpoint: Path,
    *,
    minimum: float,
) -> Dict[str, float]:
    """Ensure a checkpoint did not silently miss the evaluated architecture.

    Modal-X-only tensors are excluded from the denominator because global
    ``encode_image`` does not instantiate or consume that auxiliary branch.
    Their exclusion is reported so the result cannot be mistaken for a fused
    RGB+X dense-feature evaluation.
    """

    if minimum < 0.0 or minimum > 1.0:
        raise ValueError("--min-checkpoint-coverage must be in [0, 1]")
    payload = torch.load(str(checkpoint), map_location="cpu")
    state = _checkpoint_state_dict(payload)
    target = model.state_dict()
    matched_numel = 0
    core_numel = 0
    auxiliary_numel = 0
    matched_tensors = 0
    core_tensors = 0

    for raw_key, value in state.items():
        key = raw_key[7:] if raw_key.startswith("module.") else raw_key
        is_auxiliary = (
            ".x_branch." in f".{key}"
            or ".x_fusion_blocks." in f".{key}"
        )
        if is_auxiliary:
            auxiliary_numel += int(value.numel())
            continue
        core_tensors += 1
        core_numel += int(value.numel())
        candidates = [key]
        if key == "text.logit_scale":
            candidates.append("logit_scale")
        for candidate in candidates:
            target_value = target.get(candidate)
            if target_value is not None and tuple(target_value.shape) == tuple(value.shape):
                matched_tensors += 1
                matched_numel += int(value.numel())
                break

    del payload, state, target
    if core_numel <= 0:
        raise RuntimeError(f"checkpoint contains no core model tensors: {checkpoint}")
    coverage = matched_numel / core_numel
    print(
        f"[CHECKPOINT] core coverage={coverage:.2%} "
        f"({matched_tensors}/{core_tensors} tensors); "
        f"excluded auxiliary numel={auxiliary_numel}",
        file=sys.stderr,
    )
    if auxiliary_numel > 0:
        print(
            "[WARN] checkpoint contains Modal-X auxiliary weights, but this "
            "global RGB image-text protocol evaluates encode_image only; the "
            "x_branch/x_fusion_blocks weights are not part of this score.",
            file=sys.stderr,
        )
    if coverage < minimum:
        raise RuntimeError(
            f"checkpoint/model core parameter coverage is only {coverage:.2%}, "
            f"below --min-checkpoint-coverage={minimum:.2%}: {checkpoint}"
        )
    return {
        "core_numel_coverage": float(coverage),
        "matched_core_tensors": float(matched_tensors),
        "checkpoint_core_tensors": float(core_tensors),
        "excluded_auxiliary_numel": float(auxiliary_numel),
    }


def _image_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )


@torch.no_grad()
def encode_images(
    model,
    image_paths: Sequence[Path],
    *,
    device: torch.device,
    precision: str,
    batch_size: int,
    square_side: int,
) -> torch.Tensor:
    transform = _image_transform()
    outputs = []
    for start in tqdm(
        range(0, len(image_paths), batch_size),
        desc="encode images",
        leave=False,
    ):
        tensors = []
        for image_path in image_paths[start : start + batch_size]:
            with Image.open(image_path) as image:
                prepared = prepare_pil_for_eva(image.convert("RGB"), square_side)
                tensors.append(transform(prepared))
        batch = torch.stack(tensors, dim=0).to(device, non_blocking=True)
        with _autocast_context(device, precision):
            try:
                features = model.encode_image(batch, normalize=True)
            except TypeError:
                features = model.encode_image(batch)
        features = F.normalize(features.float(), dim=-1)
        outputs.append(features.cpu())
    return torch.cat(outputs, dim=0)


def _move_tokens_to_device(tokens, device: torch.device):
    if torch.is_tensor(tokens):
        return tokens.to(device, non_blocking=True)
    if isinstance(tokens, dict):
        return {
            key: value.to(device, non_blocking=True)
            if torch.is_tensor(value)
            else value
            for key, value in tokens.items()
        }
    raise TypeError(f"unsupported tokenizer output: {type(tokens)}")


@torch.no_grad()
def encode_texts(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    device: torch.device,
    precision: str,
    batch_size: int,
) -> torch.Tensor:
    outputs = []
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="encode texts",
        leave=False,
    ):
        tokens = tokenizer(list(texts[start : start + batch_size]))
        tokens = _move_tokens_to_device(tokens, device)
        with _autocast_context(device, precision):
            try:
                features = model.encode_text(tokens, normalize=True)
            except TypeError:
                features = model.encode_text(tokens)
        features = F.normalize(features.float(), dim=-1)
        outputs.append(features.cpu())
    return torch.cat(outputs, dim=0)


def build_similarity_matrix(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    output_path: Path,
    *,
    chunk_size: int,
    max_matrix_gb: float,
) -> np.memmap:
    n_images = int(image_features.shape[0])
    n_texts = int(text_features.shape[0])
    matrix_gb = n_images * n_texts * np.dtype(np.float32).itemsize / (1024**3)
    if matrix_gb > max_matrix_gb:
        raise RuntimeError(
            f"similarity matrix needs {matrix_gb:.2f} GiB, exceeding "
            f"--max-matrix-gb={max_matrix_gb:.2f}; increase the limit only "
            "after checking available disk space"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_images, n_texts),
    )
    text_t = text_features.float().T.contiguous()
    for start in tqdm(
        range(0, n_images, chunk_size),
        desc="cosine matrix",
        leave=False,
    ):
        stop = min(start + chunk_size, n_images)
        block = image_features[start:stop].float() @ text_t
        matrix[start:stop] = block.numpy()
    matrix.flush()
    return matrix


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fields: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_per_query_outputs(
    output_dir: Path,
    model_name: str,
    images: Sequence[Path],
    texts: Sequence[str],
    text_to_image: np.ndarray,
    evaluation: SimilarityEvaluation,
):
    safe = _safe_name(model_name)
    i2t_rows = []
    for index, image in enumerate(images):
        i2t_rows.append(
            {
                "image_index": index,
                "image": str(image),
                "best_positive_similarity": evaluation.per_query[
                    "i2t_best_positive"
                ][index],
                "hardest_negative_similarity": evaluation.per_query[
                    "i2t_hardest_negative"
                ][index],
                "hard_margin": evaluation.per_query["i2t_hard_margin"][index],
                "rank": int(evaluation.per_query["i2t_rank"][index]),
            }
        )
    write_csv(
        output_dir / "per_query" / f"{safe}_i2t.csv",
        i2t_rows,
        (
            "image_index",
            "image",
            "best_positive_similarity",
            "hardest_negative_similarity",
            "hard_margin",
            "rank",
        ),
    )

    t2i_rows = []
    for text_index, text in enumerate(texts):
        image_index = int(text_to_image[text_index])
        t2i_rows.append(
            {
                "text_index": text_index,
                "text": text,
                "positive_image": str(images[image_index]),
                "positive_similarity": evaluation.per_query[
                    "positive_similarity"
                ][text_index],
                "hardest_negative_similarity": evaluation.per_query[
                    "t2i_hardest_negative"
                ][text_index],
                "hard_margin": evaluation.per_query["t2i_hard_margin"][text_index],
                "rank": int(evaluation.per_query["t2i_rank"][text_index]),
            }
        )
    write_csv(
        output_dir / "per_query" / f"{safe}_t2i.csv",
        t2i_rows,
        (
            "text_index",
            "text",
            "positive_image",
            "positive_similarity",
            "hardest_negative_similarity",
            "hard_margin",
            "rank",
        ),
    )


def pairwise_rows(
    evaluations: Dict[str, SimilarityEvaluation],
    *,
    samples: int,
    confidence: float,
    seed: int,
    primary_model: str | None = None,
) -> List[Dict[str, Any]]:
    keys = [
        "positive_similarity",
        "i2t_hard_margin",
        "t2i_hard_margin",
        "i2t_recall_at_1",
        "t2i_recall_at_1",
        "i2t_recall_at_5",
        "t2i_recall_at_5",
        "i2t_recall_at_10",
        "t2i_recall_at_10",
    ]
    rows = []
    comparison_index = 0
    if primary_model is not None:
        if primary_model not in evaluations:
            raise ValueError(
                f"--primary-model {primary_model!r} is not one of: "
                f"{', '.join(evaluations)}"
            )
        model_pairs = [
            (primary_model, other)
            for other in evaluations
            if other != primary_model
        ]
    else:
        model_pairs = list(combinations(evaluations, 2))

    for model_a, model_b in model_pairs:
        for metric in keys:
            stats = paired_bootstrap_difference(
                evaluations[model_a].per_query[metric],
                evaluations[model_b].per_query[metric],
                samples=samples,
                confidence=confidence,
                seed=seed + comparison_index,
            )
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "delta_a_minus_b": stats["delta_mean"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "p_two_sided": stats["p_two_sided"],
                    "confidence": confidence,
                    "higher_is_better": True,
                }
            )
            comparison_index += 1
    return rows


def make_plots(
    output_dir: Path,
    evaluations: Dict[str, SimilarityEvaluation],
    *,
    max_points: int,
    seed: int,
):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib unavailable; skipping plots", file=sys.stderr)
        return

    rng = np.random.default_rng(seed)
    names = list(evaluations)

    def sampled(key: str) -> List[np.ndarray]:
        result = []
        for name in names:
            values = np.asarray(evaluations[name].per_query[key], dtype=np.float64)
            if max_points > 0 and values.size > max_points:
                indices = rng.choice(values.size, size=max_points, replace=False)
                values = values[indices]
            result.append(values)
        return result

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    axes[0].boxplot(sampled("positive_similarity"), labels=names, showfliers=False)
    axes[0].set_title("Matched image-text cosine")
    axes[0].set_ylabel("Cosine similarity")
    axes[1].boxplot(sampled("i2t_hard_margin"), labels=names, showfliers=False)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Image-to-text hard margin")
    axes[2].boxplot(sampled("t2i_hard_margin"), labels=names, showfliers=False)
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_title("Text-to-image hard margin")
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=25)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_dir / "similarity_distributions.png", dpi=220)
    figure.savefig(output_dir / "similarity_distributions.pdf")
    plt.close(figure)

    x = np.arange(len(names), dtype=np.float64)
    width = 0.12
    figure, axis = plt.subplots(figsize=(max(8.0, len(names) * 1.6), 5.0))
    metric_order = [
        ("i2t_recall_at_1", "I2T R@1"),
        ("i2t_recall_at_5", "I2T R@5"),
        ("i2t_recall_at_10", "I2T R@10"),
        ("t2i_recall_at_1", "T2I R@1"),
        ("t2i_recall_at_5", "T2I R@5"),
        ("t2i_recall_at_10", "T2I R@10"),
    ]
    for offset, (metric, label) in enumerate(metric_order):
        values = [evaluations[name].metrics[metric] for name in names]
        axis.bar(x + (offset - 2.5) * width, values, width=width, label=label)
    axis.set_xticks(x, names, rotation=25, ha="right")
    axis.set_ylabel("Recall (%)")
    axis.set_ylim(0.0, 100.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "retrieval_recall.png", dpi=220)
    figure.savefig(output_dir / "retrieval_recall.pdf")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.text_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if args.matrix_chunk_size <= 0:
        raise ValueError("--matrix-chunk-size must be positive")
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    specs = parse_model_specs(args.model)
    if args.primary_model is not None and args.primary_model not in {
        spec.name for spec in specs
    }:
        raise ValueError(
            f"--primary-model {args.primary_model!r} is not one of: "
            + ", ".join(spec.name for spec in specs)
        )
    pairs = load_pairs(
        args.manifest,
        args.image_root,
        args.image_column,
        args.text_column,
    )
    all_image_count = len({pair.image for pair in pairs})
    pairs = subsample_pairs_by_image(
        pairs,
        max_images=args.max_images,
        seed=args.seed,
    )
    images, texts, text_to_image = index_pairs(pairs)
    output_dir = args.output_dir.expanduser().resolve()
    matrix_dir = output_dir / "similarity_matrices"
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    print(
        f"[INFO] Evaluation set: {len(images)}/{all_image_count} unique images, "
        f"{len(texts)} texts",
        file=sys.stderr,
    )
    evaluations: Dict[str, SimilarityEvaluation] = {}
    summary_rows: List[Dict[str, Any]] = []

    for spec in specs:
        model, tokenizer, checkpoint_coverage = load_model_and_tokenizer(
            spec,
            clip_type=args.clip_type,
            pretrained=args.pretrained,
            device=device,
            precision=args.precision,
            min_checkpoint_coverage=args.min_checkpoint_coverage,
        )
        image_features = encode_images(
            model,
            images,
            device=device,
            precision=args.precision,
            batch_size=args.batch_size,
            square_side=args.model_input_square,
        )
        text_features = encode_texts(
            model,
            tokenizer,
            texts,
            device=device,
            precision=args.precision,
            batch_size=args.text_batch_size,
        )
        if image_features.shape[1] != text_features.shape[1]:
            raise RuntimeError(
                f"{spec.name}: image/text embedding dimensions differ: "
                f"{image_features.shape[1]} vs {text_features.shape[1]}"
            )

        matrix_path = matrix_dir / f"{_safe_name(spec.name)}.npy"
        similarity = build_similarity_matrix(
            image_features,
            text_features,
            matrix_path,
            chunk_size=args.matrix_chunk_size,
            max_matrix_gb=args.max_matrix_gb,
        )
        evaluation = evaluate_paired_similarity(
            similarity,
            text_to_image,
            ks=(1, 5, 10),
        )
        evaluations[spec.name] = evaluation
        row: Dict[str, Any] = {
            "model": spec.name,
            "checkpoint": str(spec.checkpoint),
            "checkpoint_core_numel_coverage": checkpoint_coverage[
                "core_numel_coverage"
            ],
            "checkpoint_excluded_auxiliary_numel": checkpoint_coverage[
                "excluded_auxiliary_numel"
            ],
            **evaluation.metrics,
        }
        summary_rows.append(row)
        write_per_query_outputs(
            output_dir,
            spec.name,
            images,
            texts,
            text_to_image,
            evaluation,
        )
        print(
            f"[{spec.name}] margin={evaluation.metrics['similarity_margin']:.4f}, "
            f"I2T R@1={evaluation.metrics['i2t_recall_at_1']:.2f}, "
            f"T2I R@1={evaluation.metrics['t2i_recall_at_1']:.2f}",
            file=sys.stderr,
        )

        del similarity, image_features, text_features, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(output_dir / "summary.csv", summary_rows, SUMMARY_FIELDS)
    pair_rows = pairwise_rows(
        evaluations,
        samples=args.bootstrap_samples,
        confidence=args.confidence,
        seed=args.seed,
        primary_model=args.primary_model,
    )
    write_csv(
        output_dir / "pairwise_comparison.csv",
        pair_rows,
        (
            "model_a",
            "model_b",
            "metric",
            "delta_a_minus_b",
            "ci_low",
            "ci_high",
            "p_two_sided",
            "confidence",
            "higher_is_better",
        ),
    )

    json_payload = {
        "protocol": {
            "similarity": "L2-normalized cosine; model logit_scale is not used",
            "rank_ties": "optimistic: count strictly higher negatives",
            "manifest": str(args.manifest.expanduser().resolve()),
            "num_images": len(images),
            "available_images_before_sampling": all_image_count,
            "num_texts": len(texts),
            "max_images": args.max_images,
            "clip_type": args.clip_type,
            "pretrained": args.pretrained,
            "model_input_square": args.model_input_square,
            "seed": args.seed,
            "bootstrap_samples": args.bootstrap_samples,
            "confidence": args.confidence,
            "primary_model": args.primary_model,
            "min_checkpoint_coverage": args.min_checkpoint_coverage,
        },
        "models": summary_rows,
        "pairwise_comparisons": pair_rows,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(json_payload, handle, ensure_ascii=False, indent=2)

    make_plots(
        output_dir,
        evaluations,
        max_points=args.plot_max_points,
        seed=args.seed,
    )

    if not args.keep_similarity_matrices:
        for matrix_path in matrix_dir.glob("*.npy"):
            matrix_path.unlink()
        try:
            matrix_dir.rmdir()
        except OSError:
            pass

    print(f"[DONE] Results written to: {output_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
