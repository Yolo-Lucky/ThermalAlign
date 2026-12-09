#!/usr/bin/env python3
"""Compare distilled models with COCO instance-to-text alignment.

This evaluator is intended for dense/segmentation distillation.  It reads
COCO ``instances_*.json`` annotations, extracts fused dense features from RGB
and an optional paired auxiliary image, pools each annotated instance by both
its bounding box and ground-truth mask, and compares those features with the
COCO category text embeddings.

Primary outputs are positive cosine similarity, hardest-negative margin,
micro accuracy and class-balanced mAcc@1/5.  Unlike the caption retrieval
evaluator, no global ``encode_image`` feature or image caption is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO
from torchvision.ops import roi_align
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for import_root in (REPO_ROOT, REPO_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import eval_direct_feature_miou_rgb_nir as modal_helpers  # noqa: E402
from prompts.imagenet_template import openai_imagenet_template  # noqa: E402
from similarity_metrics import paired_bootstrap_difference  # noqa: E402
from vis_distill_shared import (  # noqa: E402
    build_img_tensor,
    build_segmentor,
    letterbox_content_bbox,
    prepare_pil_for_eva,
    write_name_file,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: Path


@dataclass
class InstanceBatch:
    image_id: int
    file_name: str
    annotation_ids: np.ndarray
    labels: np.ndarray
    boxes_normalized: torch.Tensor
    masks_letterboxed: torch.Tensor
    rgb_tensor: torch.Tensor
    x_tensor: torch.Tensor | None


@dataclass
class AlignmentResult:
    summary: Dict[str, Any]
    arrays: Dict[str, np.ndarray]
    instance_rows: List[Dict[str, Any]]
    per_class_rows: List[Dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Evaluate ROI/mask instance-to-category-text alignment for multiple "
            "DeCLIP checkpoints."
        ),
    )
    parser.add_argument("--annotation-file", type=Path, required=True)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument(
        "--x-root",
        type=Path,
        default=None,
        help="Paired NIR/thermal root. Required when a checkpoint has Modal-X weights.",
    )
    parser.add_argument(
        "--x-format",
        default="",
        help="Optional auxiliary image suffix replacement, e.g. .png.",
    )
    parser.add_argument("--x-replace-from", default="")
    parser.add_argument("--x-replace-to", default="")
    parser.add_argument(
        "--x-is-single-channel",
        action="store_true",
        help="Force auxiliary image content to grayscale (input channel count is inferred from the checkpoint).",
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=CHECKPOINT",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        required=True,
        help="Original CLIP checkpoint used to construct Modal-X architectures.",
    )
    parser.add_argument("--primary-model", default="ours")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("instance_alignment_comparison")
    )
    parser.add_argument("--clip-type", default="EVA02-CLIP-B-16")
    parser.add_argument("--pretrained", default="eva")
    parser.add_argument("--mode", default="csa")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--model-input-square", type=int, default=560)
    parser.add_argument(
        "--max-images",
        type=int,
        default=1000,
        help="Deterministically sample this many annotated images; 0 means all.",
    )
    parser.add_argument("--max-instances-per-image", type=int, default=20)
    parser.add_argument("--min-instance-area", type=float, default=256.0)
    parser.add_argument("--include-crowd", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--no-verify-modal-effect",
        action="store_true",
        help="Do not compare the first fused sample against RGB-only inference.",
    )
    return parser.parse_args()


def safe_name(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value.strip())
    return value.strip("._") or "model"


def parse_model_specs(values: Sequence[str]) -> List[ModelSpec]:
    specs: List[ModelSpec] = []
    names = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --model {value!r}; expected NAME=CHECKPOINT")
        name, checkpoint_text = value.split("=", 1)
        name = name.strip()
        checkpoint = Path(checkpoint_text.strip()).expanduser().resolve()
        if not name or name in names:
            raise ValueError(f"empty or duplicate model name: {name!r}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found for {name}: {checkpoint}")
        specs.append(ModelSpec(name=name, checkpoint=checkpoint))
        names.add(name)
    if len(specs) < 2:
        raise ValueError("at least two --model entries are required")
    return specs


def checkpoint_has_modal_x(state_dict: Mapping[str, torch.Tensor]) -> bool:
    return any(
        "visual.x_branch." in str(key)
        or "visual.x_fusion_blocks." in str(key)
        for key in state_dict
    )


@torch.inference_mode()
def refresh_query_features(segmentor, class_names: Sequence[str], device: torch.device):
    """Re-encode category prompts after all checkpoint weights are loaded."""

    features = []
    for class_name in class_names:
        prompts = [template(class_name) for template in openai_imagenet_template]
        tokens = segmentor.tokenizer(prompts).to(device)
        encoded = segmentor.clip.encode_text(tokens)
        encoded = F.normalize(encoded.float(), dim=-1).mean(dim=0)
        encoded = F.normalize(encoded, dim=0)
        features.append(encoded)
    segmentor.query_features = torch.stack(features, dim=0).detach()
    segmentor.num_queries = len(class_names)
    segmentor.num_classes = len(class_names)
    segmentor.query_idx = torch.arange(len(class_names), device=device)


def load_evaluation_model(
    spec: ModelSpec,
    *,
    base_checkpoint: Path,
    class_names: Sequence[str],
    name_file: Path,
    clip_type: str,
    pretrained: str,
    mode: str,
    device: torch.device,
) -> Tuple[Any, bool, Dict[str, Any]]:
    _, state_dict, source = modal_helpers._load_checkpoint_payload(spec.checkpoint)
    use_modal_x = checkpoint_has_modal_x(state_dict)

    if use_modal_x:
        model = build_segmentor(
            clip_type,
            pretrained,
            str(base_checkpoint),
            mode,
            name_file,
            device,
        )
        modal_config = modal_helpers._infer_modal_x_config_from_checkpoint(state_dict)
        architecture_info = modal_helpers._attach_modal_x_architecture(
            model=model,
            modal_config=modal_config,
            state_dict=state_dict,
            device=device,
        )
        load_info = modal_helpers._load_distilled_state_into_complete_model(
            model=model,
            state_dict=state_dict,
        )
        modal_info = modal_helpers.enable_and_check_modal_x(model, spec.name)
        checkpoint_info = {
            "state_dict_source": source,
            "use_modal_x": True,
            "modal_config": dict(modal_config),
            "architecture_info": architecture_info,
            "load_info": load_info,
            "modal_info": modal_info,
        }
    else:
        model = build_segmentor(
            clip_type,
            pretrained,
            str(spec.checkpoint),
            mode,
            name_file,
            device,
        )
        checkpoint_info = {
            "state_dict_source": source,
            "use_modal_x": False,
        }

    model.eval()
    refresh_query_features(model, class_names, device)
    return model, use_modal_x, checkpoint_info


def resolve_x_path(
    root: Path,
    file_name: str,
    *,
    x_format: str,
    replace_from: str,
    replace_to: str,
) -> Path:
    x_name = file_name.replace(replace_from, replace_to) if replace_from else file_name
    if x_format:
        x_name = str(Path(x_name).with_suffix(x_format))
    exact = root / x_name
    if exact.is_file():
        return exact
    basename = root / Path(x_name).name
    if basename.is_file():
        return basename
    return exact


def _letterbox_mask(mask: np.ndarray, content_box: Tuple[int, int, int, int], side: int):
    x0, y0, x1, y1 = content_box
    content_w, content_h = x1 - x0, y1 - y0
    source = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    resized = source.resize((content_w, content_h), resample=Image.Resampling.NEAREST)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(resized, (x0, y0))
    return torch.from_numpy((np.asarray(canvas) > 0).astype(np.float32))


def _normalized_letterbox_box(
    bbox_xywh: Sequence[float],
    original_size: Tuple[int, int],
    content_box: Tuple[int, int, int, int],
    side: int,
) -> List[float]:
    x, y, width, height = [float(value) for value in bbox_xywh]
    original_w, original_h = original_size
    x0, y0, x1, y1 = content_box
    sx = (x1 - x0) / float(original_w)
    sy = (y1 - y0) / float(original_h)
    left = (x0 + x * sx) / side
    top = (y0 + y * sy) / side
    right = (x0 + (x + width) * sx) / side
    bottom = (y0 + (y + height) * sy) / side
    return [
        max(0.0, min(1.0, left)),
        max(0.0, min(1.0, top)),
        max(0.0, min(1.0, right)),
        max(0.0, min(1.0, bottom)),
    ]


def select_image_ids(coco: COCO, max_images: int, seed: int) -> List[int]:
    image_ids = sorted(
        image_id
        for image_id in coco.getImgIds()
        if coco.getAnnIds(imgIds=[image_id])
    )
    if max_images < 0:
        raise ValueError("--max-images must be non-negative")
    if max_images == 0 or max_images >= len(image_ids):
        return image_ids
    if max_images < 2:
        raise ValueError("--max-images must be 0 or at least 2")
    rng = np.random.default_rng(seed)
    selected = rng.choice(image_ids, size=max_images, replace=False)
    return sorted(int(value) for value in selected)


def prepare_instance_batch(
    coco: COCO,
    image_id: int,
    *,
    rgb_root: Path,
    x_root: Path | None,
    x_format: str,
    x_replace_from: str,
    x_replace_to: str,
    x_grayscale: bool,
    x_input_channels: int,
    category_to_index: Mapping[int, int],
    side: int,
    max_instances: int,
    min_area: float,
    include_crowd: bool,
    device: torch.device,
) -> InstanceBatch | None:
    image_info = coco.loadImgs([image_id])[0]
    file_name = str(image_info["file_name"])
    rgb_path = rgb_root / file_name
    if not rgb_path.is_file():
        raise FileNotFoundError(f"RGB image not found: {rgb_path}")

    annotations = coco.loadAnns(coco.getAnnIds(imgIds=[image_id]))
    annotations = [
        annotation
        for annotation in annotations
        if int(annotation.get("category_id", -1)) in category_to_index
        and float(annotation.get("area", 0.0)) >= min_area
        and (include_crowd or not int(annotation.get("iscrowd", 0)))
        and float(annotation.get("bbox", [0, 0, 0, 0])[2]) > 0
        and float(annotation.get("bbox", [0, 0, 0, 0])[3]) > 0
    ]
    annotations.sort(key=lambda annotation: (-float(annotation.get("area", 0.0)), int(annotation["id"])))
    if max_instances > 0:
        annotations = annotations[:max_instances]
    if not annotations:
        return None

    with Image.open(rgb_path) as handle:
        raw_rgb = handle.convert("RGB").copy()
    prepared_rgb = prepare_pil_for_eva(raw_rgb, side)
    rgb_tensor = build_img_tensor(prepared_rgb, device)
    content_box = letterbox_content_bbox(raw_rgb.size, prepared_rgb.size)

    x_tensor = None
    if x_root is not None:
        x_path = resolve_x_path(
            x_root,
            file_name,
            x_format=x_format,
            replace_from=x_replace_from,
            replace_to=x_replace_to,
        )
        if not x_path.is_file():
            raise FileNotFoundError(f"paired auxiliary image not found: {x_path}")
        with Image.open(x_path) as handle:
            if x_grayscale or x_input_channels == 1:
                raw_x = handle.convert("L").convert("RGB").copy()
            else:
                raw_x = handle.convert("RGB").copy()
        if raw_x.size != raw_rgb.size:
            raw_x = raw_x.resize(raw_rgb.size, resample=Image.Resampling.BILINEAR)
        prepared_x = prepare_pil_for_eva(raw_x, side)
        x_tensor = build_img_tensor(prepared_x, device)
        if x_input_channels == 1:
            x_tensor = x_tensor[:, :1]

    annotation_ids = []
    labels = []
    boxes = []
    masks = []
    for annotation in annotations:
        mask = coco.annToMask(annotation)
        if int(mask.sum()) <= 0:
            continue
        annotation_ids.append(int(annotation["id"]))
        labels.append(category_to_index[int(annotation["category_id"])])
        boxes.append(
            _normalized_letterbox_box(
                annotation["bbox"],
                raw_rgb.size,
                content_box,
                side,
            )
        )
        masks.append(_letterbox_mask(mask, content_box, side))
    if not annotation_ids:
        return None

    return InstanceBatch(
        image_id=int(image_id),
        file_name=file_name,
        annotation_ids=np.asarray(annotation_ids, dtype=np.int64),
        labels=np.asarray(labels, dtype=np.int64),
        boxes_normalized=torch.tensor(boxes, dtype=torch.float32, device=device),
        masks_letterboxed=torch.stack(masks, dim=0).to(device),
        rgb_tensor=rgb_tensor,
        x_tensor=x_tensor,
    )


@torch.inference_mode()
def extract_dense_feature_map(
    segmentor,
    rgb_tensor: torch.Tensor,
    x_tensor: torch.Tensor | None,
    *,
    use_modal_x: bool,
) -> torch.Tensor:
    visual = segmentor.clip.visual
    model_dtype = next(visual.parameters()).dtype
    rgb_tensor = rgb_tensor.to(dtype=model_dtype)
    kwargs = {
        "keep_shape": False,
        "mode": str(segmentor.mode),
    }
    if use_modal_x:
        if x_tensor is None:
            raise ValueError("Modal-X checkpoint requires a paired auxiliary image")
        kwargs["modal_x"] = x_tensor.to(dtype=model_dtype)
    dense = visual.encode_dense(rgb_tensor, **kwargs)
    tokens, grid_h, grid_w = modal_helpers._dense_to_tokens(
        dense_features=dense,
        visual=visual,
        query_dim=int(segmentor.query_features.shape[-1]),
        input_height=int(rgb_tensor.shape[-2]),
        input_width=int(rgb_tensor.shape[-1]),
    )
    feature_map = tokens.reshape(tokens.shape[0], grid_h, grid_w, tokens.shape[-1])
    feature_map = feature_map.permute(0, 3, 1, 2).contiguous().float()
    return F.normalize(feature_map, dim=1)


@torch.inference_mode()
def pool_instance_features(
    feature_map: torch.Tensor,
    boxes_normalized: torch.Tensor,
    masks_letterboxed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, _, grid_h, grid_w = feature_map.shape
    scale = boxes_normalized.new_tensor([grid_w, grid_h, grid_w, grid_h])
    boxes_grid = boxes_normalized * scale
    roi_features = roi_align(
        feature_map,
        [boxes_grid],
        output_size=(1, 1),
        spatial_scale=1.0,
        sampling_ratio=-1,
        aligned=True,
    )[..., 0, 0]
    roi_features = F.normalize(roi_features, dim=-1)

    resized_masks = F.interpolate(
        masks_letterboxed[:, None],
        size=(grid_h, grid_w),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    mask_weights = resized_masks.flatten(1)
    tokens = feature_map[0].flatten(1).T
    mask_features = mask_weights @ tokens
    mask_features = mask_features / mask_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    mask_features = F.normalize(mask_features, dim=-1)
    return roi_features, mask_features


def score_logits(logits: torch.Tensor, labels: np.ndarray) -> Dict[str, np.ndarray]:
    logits_np = logits.detach().float().cpu().numpy().astype(np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    rows = np.arange(labels.size)
    positive = logits_np[rows, labels]
    negatives = logits_np.copy()
    negatives[rows, labels] = -np.inf
    hardest_negative = negatives.max(axis=1)
    rank = 1 + np.sum(negatives > positive[:, None], axis=1)
    return {
        "positive": positive,
        "hardest_negative": hardest_negative,
        "hard_margin": positive - hardest_negative,
        "rank": rank.astype(np.int64),
        "top1": (rank <= 1).astype(np.float64) * 100.0,
        "top5": (rank <= min(5, logits_np.shape[1])).astype(np.float64) * 100.0,
    }


def macro_accuracy(values: np.ndarray, labels: np.ndarray) -> float:
    per_class = [values[labels == label].mean() for label in np.unique(labels)]
    return float(np.mean(per_class)) if per_class else float("nan")


def summarize_scores(
    prefix: str,
    scores: Mapping[str, np.ndarray],
    labels: np.ndarray,
) -> Dict[str, float]:
    return {
        f"{prefix}_positive_cosine_mean": float(scores["positive"].mean()),
        f"{prefix}_hard_margin_mean": float(scores["hard_margin"].mean()),
        f"{prefix}_micro_acc1": float(scores["top1"].mean()),
        f"{prefix}_micro_acc5": float(scores["top5"].mean()),
        f"{prefix}_macc1": macro_accuracy(scores["top1"], labels),
        f"{prefix}_macc5": macro_accuracy(scores["top5"], labels),
        f"{prefix}_mean_rank": float(scores["rank"].mean()),
        f"{prefix}_median_rank": float(np.median(scores["rank"])),
    }


def evaluate_model(
    spec: ModelSpec,
    model,
    use_modal_x: bool,
    checkpoint_info: Dict[str, Any],
    coco: COCO,
    image_ids: Sequence[int],
    class_names: Sequence[str],
    *,
    rgb_root: Path,
    x_root: Path | None,
    x_format: str,
    x_replace_from: str,
    x_replace_to: str,
    x_grayscale: bool,
    x_input_channels: int,
    category_to_index: Mapping[int, int],
    side: int,
    max_instances: int,
    min_area: float,
    include_crowd: bool,
    device: torch.device,
    verify_modal_effect: bool,
) -> AlignmentResult:
    query_features = F.normalize(model.query_features.float(), dim=-1)
    all_labels: List[np.ndarray] = []
    all_annotation_ids: List[np.ndarray] = []
    all_image_ids: List[np.ndarray] = []
    all_file_names: List[str] = []
    roi_parts: Dict[str, List[np.ndarray]] = {}
    mask_parts: Dict[str, List[np.ndarray]] = {}
    modal_effect = None
    evaluated_images = 0

    for image_id in tqdm(image_ids, desc=spec.name):
        batch = prepare_instance_batch(
            coco,
            image_id,
            rgb_root=rgb_root,
            x_root=x_root,
            x_format=x_format,
            x_replace_from=x_replace_from,
            x_replace_to=x_replace_to,
            x_grayscale=x_grayscale,
            x_input_channels=x_input_channels,
            category_to_index=category_to_index,
            side=side,
            max_instances=max_instances,
            min_area=min_area,
            include_crowd=include_crowd,
            device=device,
        )
        if batch is None:
            continue
        evaluated_images += 1
        fused_map = extract_dense_feature_map(
            model,
            batch.rgb_tensor,
            batch.x_tensor,
            use_modal_x=use_modal_x,
        )
        if use_modal_x and verify_modal_effect and modal_effect is None:
            rgb_only_map = extract_dense_feature_map(
                model,
                batch.rgb_tensor,
                None,
                use_modal_x=False,
            )
            modal_effect = float((fused_map - rgb_only_map).abs().mean().item())
            if modal_effect <= 1e-10:
                raise RuntimeError(
                    f"{spec.name}: RGB and RGB+X dense features are identical; "
                    "the auxiliary branch is not affecting inference"
                )

        roi_features, mask_features = pool_instance_features(
            fused_map,
            batch.boxes_normalized,
            batch.masks_letterboxed,
        )
        roi_scores = score_logits(roi_features @ query_features.T, batch.labels)
        mask_scores = score_logits(mask_features @ query_features.T, batch.labels)
        for key, value in roi_scores.items():
            roi_parts.setdefault(key, []).append(value)
        for key, value in mask_scores.items():
            mask_parts.setdefault(key, []).append(value)
        all_labels.append(batch.labels)
        all_annotation_ids.append(batch.annotation_ids)
        all_image_ids.append(np.full(batch.labels.shape, batch.image_id, dtype=np.int64))
        all_file_names.extend([batch.file_name] * len(batch.labels))

    if not all_labels:
        raise RuntimeError(f"{spec.name}: no valid instances were evaluated")
    labels = np.concatenate(all_labels)
    annotation_ids = np.concatenate(all_annotation_ids)
    image_ids = np.concatenate(all_image_ids)
    roi = {key: np.concatenate(values) for key, values in roi_parts.items()}
    mask = {key: np.concatenate(values) for key, values in mask_parts.items()}
    arrays: Dict[str, np.ndarray] = {
        "labels": labels,
        "annotation_ids": annotation_ids,
        "image_ids": image_ids,
    }
    arrays.update({f"roi_{key}": value for key, value in roi.items()})
    arrays.update({f"mask_{key}": value for key, value in mask.items()})

    summary: Dict[str, Any] = {
        "model": spec.name,
        "checkpoint": str(spec.checkpoint),
        "use_modal_x": use_modal_x,
        "num_images": evaluated_images,
        "num_instances": int(labels.size),
        "modal_effect_mean_abs_feature_delta": modal_effect,
        **summarize_scores("roi", roi, labels),
        **summarize_scores("mask", mask, labels),
    }

    instance_rows = []
    for index in range(labels.size):
        instance_rows.append(
            {
                "model": spec.name,
                "image_id": int(image_ids[index]),
                "file_name": all_file_names[index],
                "annotation_id": int(annotation_ids[index]),
                "class_index": int(labels[index]),
                "class_name": class_names[int(labels[index])],
                "roi_positive_cosine": roi["positive"][index],
                "roi_hardest_negative": roi["hardest_negative"][index],
                "roi_hard_margin": roi["hard_margin"][index],
                "roi_rank": int(roi["rank"][index]),
                "mask_positive_cosine": mask["positive"][index],
                "mask_hardest_negative": mask["hardest_negative"][index],
                "mask_hard_margin": mask["hard_margin"][index],
                "mask_rank": int(mask["rank"][index]),
            }
        )

    per_class_rows = []
    for class_index in np.unique(labels):
        selected = labels == class_index
        per_class_rows.append(
            {
                "model": spec.name,
                "class_index": int(class_index),
                "class_name": class_names[int(class_index)],
                "instances": int(selected.sum()),
                "roi_positive_cosine": float(roi["positive"][selected].mean()),
                "roi_hard_margin": float(roi["hard_margin"][selected].mean()),
                "roi_acc1": float(roi["top1"][selected].mean()),
                "roi_acc5": float(roi["top5"][selected].mean()),
                "mask_positive_cosine": float(mask["positive"][selected].mean()),
                "mask_hard_margin": float(mask["hard_margin"][selected].mean()),
                "mask_acc1": float(mask["top1"][selected].mean()),
                "mask_acc5": float(mask["top5"][selected].mean()),
            }
        )
    summary["checkpoint_info"] = checkpoint_info
    return AlignmentResult(summary, arrays, instance_rows, per_class_rows)


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fields: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_pairwise_rows(
    results: Mapping[str, AlignmentResult],
    *,
    primary_model: str,
    samples: int,
    confidence: float,
    seed: int,
) -> List[Dict[str, Any]]:
    if primary_model not in results:
        raise ValueError(f"primary model not found: {primary_model}")
    metric_keys = (
        "roi_positive",
        "roi_hard_margin",
        "roi_top1",
        "roi_top5",
        "mask_positive",
        "mask_hard_margin",
        "mask_top1",
        "mask_top5",
    )
    rows = []
    counter = 0
    primary = results[primary_model]
    for other_name, other in results.items():
        if other_name == primary_model:
            continue
        if not np.array_equal(primary.arrays["annotation_ids"], other.arrays["annotation_ids"]):
            raise RuntimeError(f"instance ordering differs: {primary_model} vs {other_name}")
        for metric in metric_keys:
            stats = paired_bootstrap_difference(
                primary.arrays[metric],
                other.arrays[metric],
                samples=samples,
                confidence=confidence,
                seed=seed + counter,
            )
            rows.append(
                {
                    "model_a": primary_model,
                    "model_b": other_name,
                    "metric": metric,
                    "delta_a_minus_b": stats["delta_mean"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "p_two_sided": stats["p_two_sided"],
                    "confidence": confidence,
                }
            )
            counter += 1
    return rows


def make_plots(output_dir: Path, results: Mapping[str, AlignmentResult]):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib unavailable; plots skipped", file=sys.stderr)
        return
    names = list(results)
    x = np.arange(len(names))
    width = 0.2
    metrics = (
        ("roi_macc1", "ROI mAcc@1"),
        ("roi_macc5", "ROI mAcc@5"),
        ("mask_macc1", "Mask mAcc@1"),
        ("mask_macc5", "Mask mAcc@5"),
    )
    figure, axis = plt.subplots(figsize=(max(8, 1.5 * len(names)), 5))
    for offset, (metric, label) in enumerate(metrics):
        values = [float(results[name].summary[metric]) for name in names]
        axis.bar(x + (offset - 1.5) * width, values, width, label=label)
    axis.set_xticks(x, names, rotation=25, ha="right")
    axis.set_ylabel("Class-balanced accuracy (%)")
    axis.set_ylim(0, 100)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2)
    figure.tight_layout()
    figure.savefig(output_dir / "instance_text_accuracy.png", dpi=220)
    figure.savefig(output_dir / "instance_text_accuracy.pdf")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].boxplot(
        [results[name].arrays["roi_hard_margin"] for name in names],
        labels=names,
        showfliers=False,
    )
    axes[0].set_title("ROI-to-text hard margin")
    axes[1].boxplot(
        [results[name].arrays["mask_hard_margin"] for name in names],
        labels=names,
        showfliers=False,
    )
    axes[1].set_title("Mask-to-text hard margin")
    for axis in axes:
        axis.axhline(0, color="black", linewidth=0.8)
        axis.tick_params(axis="x", labelrotation=25)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_dir / "instance_text_margin.png", dpi=220)
    figure.savefig(output_dir / "instance_text_margin.pdf")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    annotation_file = args.annotation_file.expanduser().resolve()
    rgb_root = args.rgb_root.expanduser().resolve()
    x_root = args.x_root.expanduser().resolve() if args.x_root else None
    base_checkpoint = args.base_checkpoint.expanduser().resolve()
    for path in (annotation_file, rgb_root, base_checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)
    if x_root is not None and not x_root.is_dir():
        raise FileNotFoundError(x_root)

    specs = parse_model_specs(args.model)
    if args.primary_model not in {spec.name for spec in specs}:
        raise ValueError(f"--primary-model is not in model names: {args.primary_model}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    coco = COCO(str(annotation_file))
    categories = sorted(coco.loadCats(coco.getCatIds()), key=lambda item: int(item["id"]))
    class_names = [str(category["name"]) for category in categories]
    category_to_index = {
        int(category["id"]): index for index, category in enumerate(categories)
    }
    image_ids = select_image_ids(coco, args.max_images, args.seed)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    name_file = output_dir / "coco_instance_classes.txt"
    write_name_file(class_names, name_file)

    needs_x = False
    for spec in specs:
        _, state_dict, _ = modal_helpers._load_checkpoint_payload(spec.checkpoint)
        needs_x = needs_x or checkpoint_has_modal_x(state_dict)
        del state_dict
    if needs_x and x_root is None:
        raise ValueError("at least one checkpoint has Modal-X weights; provide --x-root")

    results: Dict[str, AlignmentResult] = {}
    summary_rows = []
    all_instance_rows = []
    all_per_class_rows = []
    checkpoint_infos = {}
    for spec in specs:
        model, use_modal_x, checkpoint_info = load_evaluation_model(
            spec,
            base_checkpoint=base_checkpoint,
            class_names=class_names,
            name_file=name_file,
            clip_type=args.clip_type,
            pretrained=args.pretrained,
            mode=args.mode,
            device=device,
        )
        result = evaluate_model(
            spec,
            model,
            use_modal_x,
            checkpoint_info,
            coco,
            image_ids,
            class_names,
            rgb_root=rgb_root,
            x_root=x_root if use_modal_x else None,
            x_format=args.x_format,
            x_replace_from=args.x_replace_from,
            x_replace_to=args.x_replace_to,
            x_grayscale=args.x_is_single_channel,
            x_input_channels=int(
                checkpoint_info.get("modal_config", {}).get("in_channels", 3)
            ),
            category_to_index=category_to_index,
            side=args.model_input_square,
            max_instances=args.max_instances_per_image,
            min_area=args.min_instance_area,
            include_crowd=args.include_crowd,
            device=device,
            verify_modal_effect=not args.no_verify_modal_effect,
        )
        results[spec.name] = result
        checkpoint_infos[spec.name] = checkpoint_info
        summary_rows.append(
            {key: value for key, value in result.summary.items() if key != "checkpoint_info"}
        )
        all_instance_rows.extend(result.instance_rows)
        all_per_class_rows.extend(result.per_class_rows)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_fields = list(summary_rows[0].keys())
    write_csv(output_dir / "summary.csv", summary_rows, summary_fields)
    write_csv(
        output_dir / "per_instance.csv",
        all_instance_rows,
        (
            "model", "image_id", "file_name", "annotation_id", "class_index",
            "class_name", "roi_positive_cosine", "roi_hardest_negative",
            "roi_hard_margin", "roi_rank", "mask_positive_cosine",
            "mask_hardest_negative", "mask_hard_margin", "mask_rank",
        ),
    )
    write_csv(
        output_dir / "per_class.csv",
        all_per_class_rows,
        (
            "model", "class_index", "class_name", "instances",
            "roi_positive_cosine", "roi_hard_margin", "roi_acc1", "roi_acc5",
            "mask_positive_cosine", "mask_hard_margin", "mask_acc1", "mask_acc5",
        ),
    )
    pairwise_rows = build_pairwise_rows(
        results,
        primary_model=args.primary_model,
        samples=args.bootstrap_samples,
        confidence=args.confidence,
        seed=args.seed,
    )
    write_csv(
        output_dir / "pairwise_comparison.csv",
        pairwise_rows,
        (
            "model_a", "model_b", "metric", "delta_a_minus_b", "ci_low",
            "ci_high", "p_two_sided", "confidence",
        ),
    )
    payload = {
        "protocol": {
            "annotation_file": str(annotation_file),
            "rgb_root": str(rgb_root),
            "x_root": str(x_root) if x_root else None,
            "dataset_split_warning": (
                "If instances_train2017 is used after training on train2017, this is "
                "a training-set diagnostic rather than held-out generalization evidence."
            ),
            "num_requested_images": len(image_ids),
            "num_valid_images": int(summary_rows[0]["num_images"]),
            "num_classes": len(class_names),
            "max_instances_per_image": args.max_instances_per_image,
            "instance_selection": "largest valid instances by annotated area",
            "min_instance_area": args.min_instance_area,
            "model_input_square": args.model_input_square,
            "mode": args.mode,
            "seed": args.seed,
        },
        "models": summary_rows,
        "checkpoint_info": checkpoint_infos,
        "pairwise_comparisons": pairwise_rows,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
    make_plots(output_dir, results)

    print("\n========== Instance-to-text alignment ==========")
    for row in summary_rows:
        print(
            f"{row['model']}: ROI mAcc@1={row['roi_macc1']:.2f}, "
            f"Mask mAcc@1={row['mask_macc1']:.2f}, "
            f"ROI margin={row['roi_hard_margin_mean']:.4f}, "
            f"Mask margin={row['mask_hard_margin_mean']:.4f}"
        )
    print(f"[DONE] {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
