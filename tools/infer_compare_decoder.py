#!/usr/bin/env python3
import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.projects.deeplab import add_deeplab_config


def add_missing_multimodal_keys_for_compat(cfg) -> None:
    """
    Some config files in this repo contain newer keys that are not declared in
    every add_cat_seg_config() version (e.g. cat_seg vs cat_seg2). Predeclare
    them to avoid KeyError during merge_from_file.
    """
    if not hasattr(cfg.MODEL, "MULTIMODAL"):
        return
    mm = cfg.MODEL.MULTIMODAL
    if not hasattr(mm, "DINO_NAME"):
        mm.DINO_NAME = "dinov2_vitb14_reg"
    if not hasattr(mm, "NIR_PROMPT_CKPT"):
        mm.NIR_PROMPT_CKPT = ""
    if not hasattr(mm, "NIR_PROMPT_FALLBACK_CLIP_CKPT"):
        mm.NIR_PROMPT_FALLBACK_CLIP_CKPT = ""
    if not hasattr(mm, "NIR_MODALITY_KEY"):
        mm.NIR_MODALITY_KEY = "nir"
    if not hasattr(mm, "USE_MODAL_X_FUSION"):
        mm.USE_MODAL_X_FUSION = True
    if not hasattr(mm, "X_FUSION_LAYERS"):
        mm.X_FUSION_LAYERS = (3,6,9,11)
    if not hasattr(mm, "X_FUSION_DIM"):
        mm.X_FUSION_DIM = 0
    if not hasattr(mm, "X_FUSION_DROP"):
        mm.X_FUSION_DROP = 0.0
    if not hasattr(mm, "X_FUSION_INIT_GAMMA"):
        mm.X_FUSION_INIT_GAMMA = 0.0
    if not hasattr(mm, "X_IS_SINGLE_CHANNEL"):
        mm.X_IS_SINGLE_CHANNEL = False
    if not hasattr(mm, "ENABLE_MM_X_INJECT"):
        mm.ENABLE_MM_X_INJECT = False
    if not hasattr(mm, "ENABLE_MM_SR_INJECT"):
        mm.ENABLE_MM_SR_INJECT = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeCLIP-style direct segmentation visualization (no decoder branch)."
    )
    parser.add_argument("--config-file", default="configs/FMB_catseg.yaml", help="Config for direct segmentation.")
    parser.add_argument(
        "--weights",
        default="/home/dwp/code/CATSeg_rwkv/outputs/declip-rgb+nir-rs-12epoch-3_6/model_final.pth",
        help="Weights for direct segmentation model.",
    )
    parser.add_argument(
        "--dataset-name",
        default="mfnet_all_rgb_nir",
        help="Registered Detectron2 dataset name, e.g. potsdam_rgb_nir.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to save outputs.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Max number of samples to run. 0 means all.",
    )
    parser.add_argument(
        "--package",
        choices=["cat_seg", "cat_seg2"],
        default="cat_seg",
        help="Which package to import for model/data registration.",
    )
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Optional config overrides: KEY VALUE ...",
    )
    parser.add_argument(
        "--logit-scale",
        type=float,
        default=40.0,
        help="Logit scale before softmax in direct segmentation branch.",
    )
    parser.add_argument(
        "--slide-crop",
        type=int,
        default=0,
        help="Sliding crop size. 0 disables sliding.",
    )
    parser.add_argument(
        "--slide-stride",
        type=int,
        default=112,
        help="Sliding stride when slide-crop > 0.",
    )
    parser.add_argument(
        "--respect-ignore-label-mask",
        action="store_true",
        default=True,
        help="Force regions with GT ignore label (usually 255) to black in saved predictions.",
    )
    parser.add_argument(
        "--class-json",
        default="/home/dwp/code/CATSeg_rwkv/datasets/MFNet_8.json",
        help="Optional json file (list[str]) for zero-shot classes.",
    )
    return parser.parse_args()


def ensure_local_openclip_src(project_root: str, package_name: str) -> None:
    local_src = os.path.join(project_root, package_name, "src")
    if local_src not in sys.path:
        sys.path.insert(0, local_src)


def build_cfg(args: argparse.Namespace, package_mod) -> object:
    cfg = get_cfg()
    add_deeplab_config(cfg)
    package_mod.add_cat_seg_config(cfg)
    add_missing_multimodal_keys_for_compat(cfg)
    cfg.merge_from_file(args.config_file)
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.freeze()
    return cfg


def get_palette_from_metadata(metadata) -> List[Tuple[int, int, int]]:
    palette = []
    if hasattr(metadata, "stuff_colors") and metadata.stuff_colors:
        palette = metadata.stuff_colors
    elif hasattr(metadata, "thing_colors") and metadata.thing_colors:
        palette = metadata.thing_colors
    if not palette:
        raise ValueError(
            f"Dataset '{metadata.name}' has no official colors in metadata "
            "(stuff_colors/thing_colors)."
        )
    return [tuple(map(int, c)) for c in palette]


def save_color_mask(
    label_map: np.ndarray,
    palette: List[Tuple[int, int, int]],
    out_path: str,
    ignore_label: int = 255,
) -> None:
    h, w = label_map.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id in np.unique(label_map):
        if cls_id == ignore_label:
            continue
        if 0 <= cls_id < len(palette):
            color[label_map == cls_id] = palette[int(cls_id)]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(color).save(out_path)


def apply_ignore_mask_from_gt(
    pred_label_map: np.ndarray,
    sample_raw: Dict,
    ignore_label: int = 255,
) -> np.ndarray:
    """
    If sem_seg_file_name exists, force GT ignore-label region to ignore_label in prediction.
    This keeps black borders/invalid areas in visualization.
    """
    gt_path = sample_raw.get("sem_seg_file_name", None)
    if not gt_path or (not os.path.isfile(gt_path)):
        return pred_label_map
    gt = np.asarray(Image.open(gt_path))
    if gt.shape[:2] != pred_label_map.shape[:2]:
        return pred_label_map
    out = pred_label_map.copy()
    out[gt == ignore_label] = ignore_label
    return out


def _tokens_side_len(num_tokens: int) -> int:
    side = int(np.sqrt(num_tokens))
    if side * side != num_tokens:
        raise ValueError(f"Token count {num_tokens} is not a perfect square.")
    return side


@torch.no_grad()
def _forward_no_decoder_feature(
    catseg_model,
    batched_inputs: List[Dict],
    out_size: Tuple[int, int],
    text_embeds: torch.Tensor,
) -> torch.Tensor:
    """
    Returns dense logits in [C, H, W] aligned to out_size.
    This branch bypasses predictor.transformer/decoder and uses CLIP-image vs CLIP-text correlation.
    """
    model = catseg_model
    model.eval()

    images = [x["image"].to(model.device) for x in batched_inputs]
    modalities_batch = []
    for x in batched_inputs:
        md = {}
        if "modal_images" in x:
            for m in model.modality_vocab:
                if m in x["modal_images"]:
                    md[m] = x["modal_images"][m].to(model.device)
        modalities_batch.append(md)

    clip_images = [(x - model.clip_pixel_mean) / model.clip_pixel_std for x in images]
    from detectron2.structures import ImageList

    clip_images = ImageList.from_tensors(clip_images, model.size_divisibility)
    clip_images_resized = F.interpolate(
        clip_images.tensor,
        size=model.clip_resolution,
        mode="bilinear",
        align_corners=False,
    )

    aux_kw = {}
    if model.use_modal_x_fusion or model.use_nir_prompt:
        nir_b = model._nir_clip_batch(
            modalities_batch, model.clip_resolution, clip_images_resized.dtype
        )
        if nir_b is not None:
            if model.use_modal_x_fusion:
                aux_kw["modal_x"] = nir_b
            if model.use_nir_prompt:
                aux_kw["nir_images"] = nir_b

    if "eva" in model.clip_name.lower():
        image_features = model._eva_visual_encode_dense(
            clip_images_resized,
            modal_x=aux_kw.get("modal_x"),
            nir_images=aux_kw.get("nir_images"),
        )  # [B, N, C]
    else:
        dense = model.sem_seg_head.predictor.clip_model.encode_image(
            clip_images_resized, dense=True
        )  # [B, 1+N, C]
        image_features = dense[:, 1:, :]

    bsz, n_tokens, ch = image_features.shape
    side = _tokens_side_len(n_tokens)
    img_feat_2d = image_features.permute(0, 2, 1).reshape(bsz, ch, side, side)
    img_feat_2d = F.normalize(img_feat_2d, dim=1)

    # corr: [B, P, T, H, W]
    corr = torch.einsum("bchw,tpc->bpthw", img_feat_2d, text_embeds)
    # aggregate prompt templates
    logits = corr.mean(dim=1)  # [B, T, H, W]

    height, width = out_size
    logits = F.interpolate(
        logits, size=(height, width), mode="bilinear", align_corners=False
    )
    return logits[0]


@torch.no_grad()
def forward_without_decoder(
    catseg_model,
    batched_inputs: List[Dict],
    text_embeds: torch.Tensor,
    *,
    logit_scale: float = 40.0,
    slide_crop: int = 0,
    slide_stride: int = 112,
) -> torch.Tensor:
    """
    DeCLIP-like no-decoder prediction:
    - optional sliding-window logits accumulation
    - scale logits then softmax across classes
    Returns probability map [C, H, W].
    """
    sample = batched_inputs[0]
    img = sample["image"]
    if img.dim() == 3:
        img = img.unsqueeze(0)
    h_img, w_img = int(img.shape[-2]), int(img.shape[-1])

    if slide_crop and slide_crop > 0:
        crop = int(slide_crop)
        stride = int(slide_stride)
        h_grids = max(h_img - crop + stride - 1, 0) // stride + 1
        w_grids = max(w_img - crop + stride - 1, 0) // stride + 1
        preds = None
        count = torch.zeros(1, 1, h_img, w_img, device=catseg_model.device, dtype=torch.float32)

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * stride
                x1 = w_idx * stride
                y2 = min(y1 + crop, h_img)
                x2 = min(x1 + crop, w_img)
                y1 = max(y2 - crop, 0)
                x1 = max(x2 - crop, 0)

                patch = dict(sample)
                patch["image"] = sample["image"][:, y1:y2, x1:x2]
                if "modal_images" in sample:
                    patch_modals = {}
                    for mk, mv in sample["modal_images"].items():
                        patch_modals[mk] = mv[:, y1:y2, x1:x2]
                    patch["modal_images"] = patch_modals
                patch["height"] = int(y2 - y1)
                patch["width"] = int(x2 - x1)
                patch_logits = _forward_no_decoder_feature(
                    catseg_model,
                    [patch],
                    out_size=(int(y2 - y1), int(x2 - x1)),
                    text_embeds=text_embeds,
                )  # [C,h,w]
                if preds is None:
                    preds = torch.zeros(
                        patch_logits.shape[0], h_img, w_img,
                        device=patch_logits.device, dtype=patch_logits.dtype
                    )
                preds[:, y1:y2, x1:x2] += patch_logits
                count[:, :, y1:y2, x1:x2] += 1

        logits = preds / count.clamp_min(1.0)[0]
    else:
        logits = _forward_no_decoder_feature(
            catseg_model, batched_inputs, out_size=(h_img, w_img), text_embeds=text_embeds
        )

    probs = (logits * float(logit_scale)).softmax(dim=0)
    return probs


def build_model(cfg):
    from detectron2.modeling import build_model as d2_build_model

    model = d2_build_model(cfg)
    model.eval()
    return model


def load_no_decoder_class_names(class_json_path: str) -> List[str]:
    with open(class_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or (len(data) == 0):
        raise ValueError(f"Invalid class json: {class_json_path}, expected non-empty list[str].")
    if not all(isinstance(x, str) for x in data):
        raise ValueError(f"Invalid class json: {class_json_path}, all items must be str.")
    return data


@torch.no_grad()
def build_no_decoder_text_embeds(catseg_model, class_names: List[str]) -> torch.Tensor:
    """
    Build zero-shot text embeddings once and reuse for all images/patches.
    Returns [T, P, C].
    """
    predictor = catseg_model.sem_seg_head.predictor
    text_embeds = predictor.get_text_embeds(
        class_names, predictor.prompt_templates, predictor.clip_model, prompt=None
    )  # [T, P, C]
    text_embeds = F.normalize(text_embeds, dim=-1)
    return text_embeds


def _extract_state_dict_from_checkpoint(ckpt_obj):
    """
    Accept various checkpoint formats and return a clean model state_dict.
    """
    if isinstance(ckpt_obj, dict):
        if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
            return ckpt_obj["model"]
        if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
            return ckpt_obj["state_dict"]
        if "model_state_dict" in ckpt_obj and isinstance(ckpt_obj["model_state_dict"], dict):
            return ckpt_obj["model_state_dict"]
        # Some training checkpoints may directly store parameter tensors at top-level.
        tensor_like = {
            k: v
            for k, v in ckpt_obj.items()
            if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray)
        }
        if tensor_like:
            return tensor_like
    raise ValueError("Cannot find a valid model state_dict in checkpoint.")


def _strip_module_prefix(state_dict: dict) -> dict:
    if not state_dict:
        return state_dict
    if not all(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[len("module."):]: v for k, v in state_dict.items()}


def load_model_weights_compat(model, weights_path: str) -> None:
    """
    1) Try Detectron2 checkpoint loader first.
    2) Fallback to plain torch checkpoint loader for non-d2 checkpoints.
    """
    try:
        DetectionCheckpointer(model).resume_or_load(weights_path, resume=False)
        print(f"[load] detectron2 loader ok: {weights_path}")
        return
    except Exception as e:
        print(f"[load] detectron2 loader failed, fallback to torch.load: {weights_path}")
        print(f"[load] reason: {repr(e)}")

    ckpt = torch.load(weights_path, map_location="cpu")
    state_dict = _extract_state_dict_from_checkpoint(ckpt)
    state_dict = _strip_module_prefix(state_dict)

    # Convert ndarray to tensor if needed.
    converted = {}
    for k, v in state_dict.items():
        if isinstance(v, np.ndarray):
            converted[k] = torch.from_numpy(v)
        else:
            converted[k] = v
    state_dict = converted

    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = len(incompatible.missing_keys)
    unexpected = len(incompatible.unexpected_keys)
    print(
        f"[load] torch.load fallback done: {weights_path} | "
        f"missing_keys={missing}, unexpected_keys={unexpected}"
    )


def main() -> None:
    args = parse_args()
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ensure_local_openclip_src(project_root, args.package)

    if args.package == "cat_seg2":
        import cat_seg2 as package_mod
        from cat_seg2.data.dataset_mappers.multi_modal_dataset_mapper_eval import (
            MultiModalEvalDatasetMapper,
        )
    else:
        import cat_seg as package_mod
        from cat_seg.data.dataset_mappers.multi_modal_dataset_mapper_eval import (
            MultiModalEvalDatasetMapper,
        )

    cfg = build_cfg(args, package_mod)
    model = build_model(cfg)
    load_model_weights_compat(model, cfg.MODEL.WEIGHTS)
    mapper = MultiModalEvalDatasetMapper(cfg, is_train=False)

    if args.class_json:
        class_names = load_no_decoder_class_names(args.class_json)
    else:
        class_names = list(model.sem_seg_head.predictor.test_class_texts)
    text_embeds = build_no_decoder_text_embeds(model, class_names)

    dataset_dicts = DatasetCatalog.get(args.dataset_name)
    metadata = MetadataCatalog.get(args.dataset_name)
    palette = get_palette_from_metadata(metadata)
    ignore_label = int(getattr(metadata, "ignore_label", 255))

    out_dir = os.path.join(args.output_dir, "seg_visualization")
    os.makedirs(out_dir, exist_ok=True)

    max_samples = args.max_samples if args.max_samples > 0 else len(dataset_dicts)
    run_items = dataset_dicts[:max_samples]

    model.to(torch.device(cfg.MODEL.DEVICE))

    with torch.no_grad():
        for idx, raw in enumerate(run_items, start=1):
            sample = mapper(raw)
            sample.setdefault("height", raw.get("height"))
            sample.setdefault("width", raw.get("width"))
            batched_inputs = [sample]

            out = forward_without_decoder(
                model,
                batched_inputs,
                text_embeds,
                logit_scale=args.logit_scale,
                slide_crop=args.slide_crop,
                slide_stride=args.slide_stride,
            )  # [C,H,W]
            pred = out.argmax(dim=0).to("cpu").numpy().astype(np.uint8)

            if args.respect_ignore_label_mask:
                pred = apply_ignore_mask_from_gt(pred, raw, ignore_label=ignore_label)

            stem = os.path.splitext(os.path.basename(raw["file_name"]))[0]
            save_color_mask(
                pred,
                palette,
                os.path.join(out_dir, f"{stem}_seg.png"),
                ignore_label=ignore_label,
            )
            print(f"[{idx}/{len(run_items)}] done: {stem}")

    print(f"Saved segmentation outputs to: {out_dir}")


if __name__ == "__main__":
    main()
