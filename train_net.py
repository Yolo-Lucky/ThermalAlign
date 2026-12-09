# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
MaskFormer Training Script.

This script is a simplified version of the training script in detectron2/tools.
"""
# --- numpy alias hotfix for numpy>=1.24 ---
import numpy as np
for _name, _alias in {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
}.items():
    if not hasattr(np, _name):
        setattr(np, _name, _alias)
if not hasattr(np, "long"):
    np.long = int
# --- end hotfix ---
# SEED = 33593830
import copy
import itertools
import logging
import os
import sys
from collections import OrderedDict
from typing import Any, Dict, List, Set
from PIL import ImageDraw, ImageFont
import cv2
import torch
from torch.nn.parallel import DistributedDataParallel as DDP  # ✅ 显式导入并覆盖封装

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg, CfgNode as CN
from detectron2.data import MetadataCatalog, build_detection_train_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.engine.train_loop import HookBase
from detectron2.evaluation import (
    CityscapesInstanceEvaluator,
    CityscapesSemSegEvaluator,
    COCOEvaluator,
    COCOPanopticEvaluator,
    DatasetEvaluators,
    SemSegEvaluator,
    verify_results,
    DatasetEvaluator,
)
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger
from detectron2.utils.file_io import PathManager

from PIL import Image
import glob
import pycocotools.mask as mask_util
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.comm import all_gather, is_main_process, synchronize
import json
import csv
from detectron2.data import build_detection_test_loader
from detectron2.data import DatasetMapper, build_detection_test_loader
import detectron2.engine.defaults as d2_defaults

# os.environ["DETECTRON2_DATASETS"] = "/mnt/SSD8T/home/wjj/dataset"
os.environ["DETECTRON2_DATASETS"] = "/"

# Ensure this repo's open_clip is imported before any external project paths.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_LOCAL_OPENCLIP_SRC = os.path.join(_PROJECT_ROOT, "cat_seg", "src")
if _LOCAL_OPENCLIP_SRC not in sys.path:
    sys.path.insert(0, _LOCAL_OPENCLIP_SRC)

# MaskFormer
from cat_seg import (
    DETRPanopticDatasetMapper,
    MaskFormerPanopticDatasetMapper,
    MaskFormerSemanticDatasetMapper,
    MultimodalSemanticDatasetMapper,
    MultiModalEvalDatasetMapper,
    SemanticSegmentorWithTTA,
    add_cat_seg_config,
)


# Patch detectron2's DDP wrapper so DefaultTrainer really enables unused param detection.
_ORIG_CREATE_DDP_MODEL = d2_defaults.create_ddp_model


def _create_ddp_model_with_unused(model, *, fp16_compression=False, **kwargs):
    kwargs.setdefault("broadcast_buffers", False)
    kwargs.setdefault("find_unused_parameters", True)
    return _ORIG_CREATE_DDP_MODEL(model, fp16_compression=fp16_compression, **kwargs)


d2_defaults.create_ddp_model = _create_ddp_model_with_unused




def get_default_palette(num_classes):
    """生成默认的语义分割调色板"""
    palette = []
    np.random.seed(42)  # 固定随机种子保证颜色一致
    # np.random.seed(SEED)
    for _ in range(num_classes):
        palette.append(np.random.randint(0, 255, 3).tolist())
    # 背景类（最后一类）设为黑色
    if len(palette) > 0:
        palette[-1] = [0, 0, 0]
    return palette


class UnusedParamDebugHook(HookBase):
    """
    Print parameters with `grad is None` to map DDP "unused parameter indices".
    """

    def __init__(self, max_steps=5):
        self.max_steps = max_steps
        self._logger = logging.getLogger("detectron2")

    def after_step(self):
        # Only print in the first few steps to avoid noisy logs.
        if self.trainer.iter >= self.max_steps:
            return

        model = self.trainer.model
        if hasattr(model, "module"):
            model = model.module

        missing = []
        for idx, (name, p) in enumerate(model.named_parameters()):
            if p.requires_grad and p.grad is None:
                missing.append((idx, name, tuple(p.shape)))

        if missing:
            preview = ", ".join([f"{i}:{n}:{s}" for i, n, s in missing[:20]])
            self._logger.warning(
                "[UnusedParamDebug] iter=%d found %d params with grad=None. First entries: %s",
                self.trainer.iter,
                len(missing),
                preview,
            )
        else:
            self._logger.info(
                "[UnusedParamDebug] iter=%d all trainable params got gradients.",
                self.trainer.iter,
            )


# 📌 新增：论文风格语义分割可视化保存函数
def _get_vis_font(size=12):
    """
    尽量使用 TrueType 字体，避免 ImageFont.load_default(size=xx)
    在部分 Pillow 版本中报错：Only supported for TrueType fonts。
    """
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    ]
    for font_path in font_candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _get_dataset_palette(metadata):
    """
    获取数据集原始颜色映射模板：
    1. NYUDepthv2 特殊模板；
    2. metadata.stuff_colors；
    3. metadata.thing_colors；
    4. 默认固定随机 palette。
    """
    palette = None
    dataset_name = getattr(metadata, "name", "")

    if isinstance(dataset_name, str) and dataset_name.startswith("nyudepthv2"):
        try:
            from cat_seg.data.datasets.register_nyu_depthv2 import NYU40_COLORS
            palette = NYU40_COLORS
            logging.info(f"使用 NYUDepthv2 统一模板调色板，共 {len(palette)} 种颜色")
        except Exception as e:
            logging.warning(f"导入 NYU40_COLORS 失败，将回退使用 metadata / 默认调色板: {e}")

    if palette is None and hasattr(metadata, "stuff_colors") and len(metadata.stuff_colors) > 0:
        palette = metadata.stuff_colors
        logging.info(f"使用 metadata.stuff_colors，共 {len(palette)} 种颜色")
    elif palette is None and hasattr(metadata, "thing_colors") and len(metadata.thing_colors) > 0:
        palette = metadata.thing_colors
        logging.info(f"使用 metadata.thing_colors，共 {len(palette)} 种颜色")

    if palette is None:
        if hasattr(metadata, "stuff_classes") and len(metadata.stuff_classes) > 0:
            num_classes = len(metadata.stuff_classes)
        elif hasattr(metadata, "thing_classes") and len(metadata.thing_classes) > 0:
            num_classes = len(metadata.thing_classes)
        else:
            num_classes = getattr(metadata, "num_classes", 0) or 0
        palette = get_default_palette(num_classes)
        logging.warning(
            f"⚠️ 数据集 {dataset_name} 未配置 stuff_colors/thing_colors，"
            f"使用默认随机调色板（{num_classes} 类）"
        )

    palette = np.asarray(palette, dtype=np.uint8)
    return palette


def _get_dataset_class_names(metadata, num_palette_classes):
    """
    获取类别名称，用于在可视化图中绘制黑底白字的小标签。
    """
    if hasattr(metadata, "stuff_classes") and len(metadata.stuff_classes) > 0:
        return list(metadata.stuff_classes)
    if hasattr(metadata, "thing_classes") and len(metadata.thing_classes) > 0:
        return list(metadata.thing_classes)
    return [f"cls_{i}" for i in range(num_palette_classes)]


def _read_original_rgb(img_filename, target_hw):
    """
    读取原始 RGB 图像，并 resize 到预测分割图大小。
    """
    target_h, target_w = target_hw

    try:
        with PathManager.open(img_filename, "rb") as f:
            image = Image.open(f).convert("RGB")
            image = np.asarray(image)
    except Exception as e:
        logging.warning(f"读取原图失败，将只保存纯色分割图: {img_filename}, error={e}")
        return None

    if image.shape[:2] != (target_h, target_w):
        image = cv2.resize(
            image,
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        )

    return image


def _colorize_mask_with_palette(pred_seg, palette, ignore_index=255):
    """
    使用原始映射模板将类别 ID 转为彩色分割图。
    ignore_index 保持黑色。
    """
    h, w = pred_seg.shape
    seg_color = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_id in np.unique(pred_seg):
        cls_id_int = int(cls_id)
        if cls_id_int == ignore_index:
            seg_color[pred_seg == cls_id_int] = [0, 0, 0]
            continue
        if cls_id_int < 0 or cls_id_int >= len(palette):
            continue
        seg_color[pred_seg == cls_id_int] = palette[cls_id_int]

    return seg_color


def _draw_black_contours(vis_rgb, pred_seg, ignore_index=255, thickness=1):
    """
    绘制黑色类别边界，使结果接近论文中带黑边的可视化效果。
    同时 ignore_index=255 的区域也会保持黑色。
    """
    if thickness <= 0:
        return vis_rgb

    out = vis_rgb.copy()

    for cls_id in np.unique(pred_seg):
        cls_id_int = int(cls_id)
        if cls_id_int == ignore_index or cls_id_int < 0:
            continue

        cls_mask = (pred_seg == cls_id_int).astype(np.uint8)
        if cls_mask.sum() == 0:
            continue

        contours, _ = cv2.findContours(
            cls_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(out, contours, -1, (255,255,255), thickness)

    # 关键：GT 中原本 255 / 黑边区域继续保持黑色，不被 overlay 覆盖
    out[pred_seg == ignore_index] = [0, 0, 0]
    return out


def _draw_class_labels_like_paper(
    vis_rgb,
    pred_seg,
    class_names,
    palette,
    ignore_index=255,
    min_area=120,
    max_labels=18,
    font_size=10,
):
    """
    仿照参考图绘制紧凑型类别标签：

    1. 深灰/黑色半透明矩形底；
    2. 文字颜色与该类别在官方 palette 中的映射颜色一致；
    3. 标签框紧贴文字，仅保留很小的内边距；
    4. 标签位置尽量选择在分割区域内部，而不是直接使用几何质心；
    5. ignore_index（默认 255）区域不绘制标签。
    """
    # 使用 RGBA 图层绘制半透明标签底色，最后再转回 RGB。
    base_pil = Image.fromarray(vis_rgb).convert("RGBA")
    label_layer = Image.new("RGBA", base_pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(label_layer)
    font = _get_vis_font(font_size)

    label_count = 0
    h, w = pred_seg.shape

    # 参考图中的标签非常紧凑。
    pad_x = max(1, int(round(font_size * 0.08)))
    pad_y = max(0, int(round(font_size * 0.02)))

    # 深灰黑色半透明底，效果接近参考图。
    label_bg = (20, 20, 20, 220)

    for cls_id in np.unique(pred_seg):
        cls_id_int = int(cls_id)

        if cls_id_int == ignore_index:
            continue
        if cls_id_int < 0 or cls_id_int >= len(class_names):
            continue
        if cls_id_int >= len(palette):
            continue

        # 字体颜色严格使用当前类别的官方颜色映射。
        cls_color = np.asarray(palette[cls_id_int], dtype=np.uint8).reshape(-1)
        if cls_color.size < 3:
            continue
        label_fg = (
            int(cls_color[0]),
            int(cls_color[1]),
            int(cls_color[2]),
            255,
        )

        cls_mask = (pred_seg == cls_id_int).astype(np.uint8)
        if int(cls_mask.sum()) < min_area:
            continue

        num_components, component_map, stats, _ = cv2.connectedComponentsWithStats(
            cls_mask,
            connectivity=8,
        )

        components = []
        for comp_id in range(1, num_components):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            component_mask = (component_map == comp_id).astype(np.uint8)

            # 使用距离变换寻找离边界最远的区域内部点。
            # 相比几何质心，它更不容易落到细长区域之外。
            distance = cv2.distanceTransform(component_mask, cv2.DIST_L2, 5)
            max_index = int(np.argmax(distance))
            anchor_y, anchor_x = np.unravel_index(max_index, distance.shape)

            components.append(
                {
                    "area": area,
                    "anchor": (int(anchor_x), int(anchor_y)),
                }
            )

        # 继续保留原逻辑：每个类别最多标注最大的两个连通区域。
        components = sorted(
            components,
            key=lambda item: -item["area"],
        )[:2]

        for component in components:
            if label_count >= max_labels:
                composed = Image.alpha_composite(base_pil, label_layer)
                return np.asarray(composed.convert("RGB"))

            text = str(class_names[cls_id_int])
            anchor_x, anchor_y = component["anchor"]

            # textbbox 可能包含非零的左/上偏移，需要在绘制坐标中补偿。
            text_bbox = draw.textbbox((0, 0), text, font=font)
            bbox_left, bbox_top, bbox_right, bbox_bottom = text_bbox
            text_w = bbox_right - bbox_left
            text_h = bbox_bottom - bbox_top

            box_w = text_w + 2 * pad_x
            box_h = text_h + 2 * pad_y

            # 标签框以区域内部点为中心。
            x1 = int(round(anchor_x - box_w / 2.0))
            y1 = int(round(anchor_y - box_h / 2.0))

            # 限制标签框不超出图像边界。
            x1 = max(0, min(x1, max(w - box_w, 0)))
            y1 = max(0, min(y1, max(h - box_h, 0)))
            x2 = x1 + box_w
            y2 = y1 + box_h

            # 不画外边框，保持参考图中的简洁、紧凑样式。
            draw.rectangle(
                [x1, y1, x2, y2],
                fill=label_bg,
            )

            draw.text(
                (
                    x1 + pad_x - bbox_left,
                    y1 + pad_y - bbox_top,
                ),
                text,
                fill=label_fg,
                font=font,
            )

            label_count += 1

    composed = Image.alpha_composite(base_pil, label_layer)
    return np.asarray(composed.convert("RGB"))

def save_semantic_segmentation_vis(
    pred_seg,
    img_filename,
    metadata,
    save_root,
    output_subdir="seg_visualization",
    alpha=0.65,
    ignore_index=255,
    draw_labels=True,
    draw_black_contour=True,
    contour_thickness=1,
    min_label_area=120,
    max_labels=18,
    font_size=10,
):
    """
    保存纯色语义分割可视化结果。

    可视化效果：
    1. 不读取、也不叠加原始 RGB 图像；
    2. 使用数据集官方 metadata.stuff_colors / metadata.thing_colors 映射；
    3. NYUDepthv2 继续使用代码中已有的 NYU40_COLORS；
    4. pred_seg == ignore_index（默认 255）的区域保持黑色；
    5. 可选绘制黑色类别边界；
    6. 在预测区域中心绘制白底黑字标签。

    注意：
        alpha 参数仅为保持原函数调用接口不变，当前纯色 mask 模式下不参与计算。
    """
    save_dir = os.path.join(save_root, output_subdir)
    os.makedirs(save_dir, exist_ok=True)

    pred_seg = np.asarray(pred_seg).astype(np.int64)

    # 保留原有官方颜色映射加载逻辑，不更改类别 ID 与颜色的对应关系。
    palette = _get_dataset_palette(metadata)
    class_names = _get_dataset_class_names(metadata, len(palette))

    # 直接生成纯色分割结果，不与原始 RGB 图像做 alpha overlay。
    # _colorize_mask_with_palette 内部会令 ignore_index=255 区域保持黑色。
    vis_rgb = _colorize_mask_with_palette(
        pred_seg=pred_seg,
        palette=palette,
        ignore_index=ignore_index,
    )

    # 可选黑色类别边界。
    if draw_black_contour:
        vis_rgb = _draw_black_contours(
            vis_rgb=vis_rgb,
            pred_seg=pred_seg,
            ignore_index=ignore_index,
            thickness=contour_thickness,
        )

    # 深色标签底，文字颜色与对应类别的官方 palette 颜色一致。
    # ignore_index 区域不会添加标签。
    if draw_labels:
        vis_rgb = _draw_class_labels_like_paper(
            vis_rgb=vis_rgb,
            pred_seg=pred_seg,
            class_names=class_names,
            palette=palette,
            ignore_index=ignore_index,
            min_area=min_label_area,
            max_labels=max_labels,
            font_size=font_size,
        )

    img_basename = os.path.basename(img_filename)
    save_filename = os.path.splitext(img_basename)[0] + "_seg.png"
    save_path = os.path.join(save_dir, save_filename)

    Image.fromarray(vis_rgb).save(save_path)
    logging.info(f"纯色分割可视化图已保存至: {save_path}")


# # 📌 最终完整版：无任何报错+原生metadata+文字+轮廓+双重兜底+分布式兼容
# def save_semantic_segmentation_vis(pred_seg, img_filename, metadata, save_root):
#     """
#     保存语义分割可视化结果 (完整保留原逻辑+新增标注+轮廓+全报错修复)
#     Args:
#         pred_seg: 二维numpy数组，形状(H,W)，每个像素值为类别ID
#         img_filename: 原始图片文件名（用于生成保存名）
#         metadata: 数据集的Metadata对象（包含颜色映射+类别名）
#         save_root: 保存根目录
#     """
#     # 1. 创建保存目录 【原逻辑不变】
#     save_dir = os.path.join(save_root, "seg_visualization")
#     os.makedirs(save_dir, exist_ok=True)
#
#     # 2. 获取颜色映射【完全保留你原有的优先级判断逻辑，一行未改】
#     if hasattr(metadata, "stuff_colors") and len(metadata.stuff_colors) > 0:
#         palette = metadata.stuff_colors
#         logging.info(f"使用metadata中定义的stuff_colors，共{len(palette)}种颜色")
#     elif hasattr(metadata, "thing_colors") and len(metadata.thing_colors) > 0:
#         palette = metadata.thing_colors
#         logging.info(f"使用metadata中定义的thing_colors，共{len(palette)}种颜色")
#     else:
#         # ✅ 核心修复：用 len(metadata.stuff_classes) 替代 metadata.num_classes 彻底解决报错
#         num_cls = len(metadata.stuff_classes) if hasattr(metadata, "stuff_classes") else 37
#         palette = get_default_palette(num_cls)
#         logging.warning(f"⚠️ 数据集{metadata.name}未配置stuff_colors/thing_colors，使用默认随机调色板")
#
#     # 3. 将类别ID映射为彩色图【完全保留你原逻辑，包括255背景设黑色】
#     h, w = pred_seg.shape
#     seg_color = np.zeros((h, w, 3), dtype=np.uint8)
#     seg_color[pred_seg == 255] = [0, 0, 0]  # 背景强制黑色，和调色板一致
#     for cls_id in np.unique(pred_seg):
#         if cls_id < len(palette):
#             seg_color[pred_seg == cls_id] = palette[cls_id]
#
#     # 4. 获取metadata原生的类别名称（和颜色严格对应）
#     class_names = []
#     if hasattr(metadata, "stuff_classes") and len(metadata.stuff_classes) > 0:
#         class_names = metadata.stuff_classes
#     elif hasattr(metadata, "thing_classes") and len(metadata.thing_classes) > 0:
#         class_names = metadata.thing_classes
#     else:
#         class_names = [f"cls_{i}" for i in range(len(palette))]
#
#     # 5. 绘制【类别文字标签】在对应分割区域上
#     seg_pil = Image.fromarray(seg_color)
#     draw = ImageDraw.Draw(seg_pil)
#     # 兼容所有环境的字体加载方案，兜底处理
#     try:
#         font = ImageFont.load_default(size=12)
#     except Exception as e:
#         font = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans.ttf", 12)
#
#     # 遍历所有出现过的有效类别ID，跳过背景255 + 越界ID
#     for cls_id in np.unique(pred_seg):
#         if cls_id == 255 or cls_id >= len(class_names):
#             continue
#         cls_name = class_names[cls_id]
#         cls_mask = pred_seg == cls_id
#         # ✅ 修复潜在报错：空mask时跳过，避免np.where返回空数组导致报错
#         if not np.any(cls_mask):
#             continue
#         # 计算区域中心坐标
#         y_coords, x_coords = np.where(cls_mask)
#         x_center = int(np.mean(x_coords))
#         y_center = int(np.mean(y_coords))
#         # 绘制白底黑字，文字永不遮挡
#         text_bbox = draw.textbbox((x_center, y_center), cls_name, font=font)
#         draw.rectangle(text_bbox, fill=(0,0,0))
#         draw.text((x_center, y_center), cls_name, fill=(255,255,255), font=font)
#
#     # 6. 绘制【区域白色细轮廓】，强化类别边界
#     seg_cv2 = cv2.cvtColor(np.array(seg_pil), cv2.COLOR_RGB2BGR)
#     contour_thickness = 1
#     for cls_id in np.unique(pred_seg):
#         if cls_id == 255:
#             continue
#         cls_mask = (pred_seg == cls_id).astype(np.uint8) * 255
#         contours, _ = cv2.findContours(cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         cv2.drawContours(seg_cv2, contours, -1, (255, 255, 255), contour_thickness)
#     seg_pil = Image.fromarray(cv2.cvtColor(seg_cv2, cv2.COLOR_BGR2RGB))
#
#     # 7. 生成保存文件名+保存【原逻辑不变】
#     img_basename = os.path.basename(img_filename)
#     save_filename = os.path.splitext(img_basename)[0] + "_seg.png"
#     save_path = os.path.join(save_dir, save_filename)
#     seg_pil.save(save_path)
#     logging.info(f"分割可视化图已保存至: {save_path}")
#


class VOCbEvaluator(SemSegEvaluator):
    """
    Evaluate semantic segmentation metrics.
    """
    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            output = output["sem_seg"].argmax(dim=0).to(self._cpu_device)
            pred = np.array(output, dtype=np.int_)
            pred[pred >= 20] = 20
            with PathManager.open(self.input_file_to_gt_file[input["file_name"]], "rb") as f:
                gt = np.array(Image.open(f), dtype=np.int_)

            gt[gt == self._ignore_label] = self._num_classes

            self._conf_matrix += np.bincount(
                (self._num_classes + 1) * pred.reshape(-1) + gt.reshape(-1),
                minlength=self._conf_matrix.size,
            ).reshape(self._conf_matrix.shape)

            self._predictions.extend(self.encode_json_sem_seg(pred, input["file_name"]))

# ============================================================
# 📌 Per-class metric helpers: IoU / Acc / pixel-level AP
# ============================================================
def binary_average_precision(y_true, y_score):
    """
    Compute binary Average Precision for one semantic class.

    Notes:
        - This is pixel-level AP for semantic segmentation.
        - It is NOT COCO instance AP.
        - If a class has no positive GT pixels, returns np.nan.
    """
    y_true = np.asarray(y_true).astype(np.uint8)
    y_score = np.asarray(y_score).astype(np.float32)

    if y_true.size == 0 or int(y_true.sum()) == 0:
        return np.nan

    order = np.argsort(-y_score)
    y_true = y_true[order]

    tp = np.cumsum(y_true)
    fp = np.cumsum(1 - y_true)

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp[-1], 1)

    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = np.sum((recall - recall_prev) * precision)

    return float(ap)


# 📌 新增：扩展默认 SemSegEvaluator，支持保存可视化 + 输出每类 IoU / Acc / AP
class CustomSemSegEvaluator(SemSegEvaluator):
    """
    Semantic segmentation evaluator with:
        1. paper-style visualization saving;
        2. per-class IoU;
        3. per-class Acc;
        4. per-class pixel-level AP and mAP.

    Important:
        - mIoU / mAcc are computed from the confusion matrix.
        - mAP here is pixel-level AP, using each class probability map as confidence.
        - It is different from COCO instance segmentation AP.
    """

    def __init__(self, dataset_name, cfg, distributed=True, output_dir=None):
        super().__init__(dataset_name, distributed=distributed, output_dir=output_dir)
        self.cfg = cfg
        self.metadata = MetadataCatalog.get(dataset_name)

        if hasattr(self.metadata, "stuff_classes") and len(self.metadata.stuff_classes) > 0:
            self.class_names = list(self.metadata.stuff_classes)
        elif hasattr(self.metadata, "thing_classes") and len(self.metadata.thing_classes) > 0:
            self.class_names = list(self.metadata.thing_classes)
        else:
            self.class_names = [f"class_{i}" for i in range(self._num_classes)]

        # AP 计算可能占用较多内存。
        # 每张图每类最多采样多少个有效像素；设为 0 表示使用全部像素。
        self.ap_max_pixels_per_image = int(getattr(cfg.TEST, "PER_CLASS_AP_MAX_PIXELS", 20000)) \
            if hasattr(cfg.TEST, "PER_CLASS_AP_MAX_PIXELS") else 20000

    def reset(self):
        super().reset()

        # 每个类别保存若干 batch 的 score / binary target，用于最终计算 pixel-level AP。
        self._ap_scores = [[] for _ in range(self._num_classes)]
        self._ap_targets = [[] for _ in range(self._num_classes)]

    def _resize_logits_to_gt(self, sem_seg_logits, gt_shape):
        """Resize logits to GT size if necessary."""
        if tuple(sem_seg_logits.shape[-2:]) == tuple(gt_shape):
            return sem_seg_logits

        return torch.nn.functional.interpolate(
            sem_seg_logits.unsqueeze(0),
            size=gt_shape,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    def _collect_ap_scores(self, sem_seg_logits, gt):
        """
        Collect confidence scores for pixel-level AP.

        Args:
            sem_seg_logits: torch.Tensor, shape [C, H, W]
            gt: np.ndarray, shape [H, W]
        """
        sem_seg_logits = self._resize_logits_to_gt(sem_seg_logits, gt.shape)

        # 只取 evaluator 管理的类别数量。
        num_eval_classes = min(int(sem_seg_logits.shape[0]), int(self._num_classes))
        if num_eval_classes <= 0:
            return

        sem_seg_logits = sem_seg_logits[:num_eval_classes]

        with torch.no_grad():
#             prob = torch.softmax(sem_seg_logits, dim=0).detach().cpu().numpy()
            prob = torch.softmax(sem_seg_logits.float(), dim=0).detach().cpu().numpy()

        gt_flat = gt.reshape(-1)
        valid = gt_flat != self._ignore_label
        valid_indices = np.where(valid)[0]

        if valid_indices.size == 0:
            return

        # 随机采样一部分像素，避免保存所有像素导致内存过大。
        if self.ap_max_pixels_per_image is not None and self.ap_max_pixels_per_image > 0:
            if valid_indices.size > self.ap_max_pixels_per_image:
                valid_indices = np.random.choice(
                    valid_indices,
                    size=self.ap_max_pixels_per_image,
                    replace=False,
                )

        gt_valid = gt_flat[valid_indices]

        for cls_id in range(num_eval_classes):
            score_c = prob[cls_id].reshape(-1)[valid_indices].astype(np.float32)
            target_c = (gt_valid == cls_id).astype(np.uint8)

            self._ap_scores[cls_id].append(score_c)
            self._ap_targets[cls_id].append(target_c)

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            # output["sem_seg"] shape: [C, H, W]
#             sem_seg_logits = output["sem_seg"].detach().to(self._cpu_device)
            sem_seg_logits = output["sem_seg"].detach().float().to(self._cpu_device)

            with PathManager.open(self.input_file_to_gt_file[input["file_name"]], "rb") as f:
                gt = np.array(Image.open(f), dtype=np.int_)

            # 1. 在 argmax 之前收集每类概率，用于 pixel-level AP / mAP。
            self._collect_ap_scores(sem_seg_logits, gt)

            # 2. 将 logits resize 到 GT 尺寸，再 argmax 得到预测 label map。
            sem_seg_logits_for_pred = self._resize_logits_to_gt(sem_seg_logits, gt.shape)
            pred = sem_seg_logits_for_pred.argmax(dim=0).numpy().astype(np.int_)

            # 3. 保留 GT 中原始 ignore=255 区域，主要用于可视化。
            gt_255_mask = gt == self._ignore_label
            pred[gt_255_mask] = self._ignore_label

            # 4. 保存分割可视化图。
            if self.cfg.TEST.SAVE_SEG_VIS.ENABLED:
                save_semantic_segmentation_vis(
                    pred_seg=pred,
                    img_filename=input["file_name"],
                    metadata=self.metadata,
                    save_root=self.cfg.OUTPUT_DIR,
                    output_subdir=self.cfg.TEST.SAVE_SEG_VIS.OUTPUT_SUBDIR,
                    alpha=self.cfg.TEST.SAVE_SEG_VIS.ALPHA,
                    ignore_index=self._ignore_label,
                    draw_labels=self.cfg.TEST.SAVE_SEG_VIS.DRAW_LABELS,
                    draw_black_contour=self.cfg.TEST.SAVE_SEG_VIS.DRAW_BLACK_CONTOUR,
                    contour_thickness=self.cfg.TEST.SAVE_SEG_VIS.CONTOUR_THICKNESS,
                    min_label_area=self.cfg.TEST.SAVE_SEG_VIS.MIN_LABEL_AREA,
                    max_labels=self.cfg.TEST.SAVE_SEG_VIS.MAX_LABELS,
                    font_size=self.cfg.TEST.SAVE_SEG_VIS.FONT_SIZE,
                )

            # 5. 计算混淆矩阵。
            # Detectron2 SemSegEvaluator 的 convention：
            #   row = pred, col = gt。
            gt_for_metric = gt.copy()
            gt_for_metric[gt_for_metric == self._ignore_label] = self._num_classes

            pred_for_metric = pred.copy()
            pred_for_metric[pred_for_metric == self._ignore_label] = self._num_classes
            pred_for_metric[pred_for_metric >= self._num_classes] = self._num_classes
            pred_for_metric[pred_for_metric < 0] = self._num_classes

            self._conf_matrix += np.bincount(
                (self._num_classes + 1) * pred_for_metric.reshape(-1)
                + gt_for_metric.reshape(-1),
                minlength=self._conf_matrix.size,
            ).reshape(self._conf_matrix.shape)

            self._predictions.extend(
                self.encode_json_sem_seg(pred, input["file_name"])
            )

    def _merge_distributed_results(self):
        if not self._distributed:
            return True

        synchronize()

        conf_matrix_list = all_gather(self._conf_matrix)
        self._conf_matrix = np.zeros_like(self._conf_matrix)
        for conf_matrix in conf_matrix_list:
            self._conf_matrix += conf_matrix

        predictions = all_gather(self._predictions)
        self._predictions = list(itertools.chain(*predictions))

        ap_scores_all = all_gather(self._ap_scores)
        ap_targets_all = all_gather(self._ap_targets)

        merged_scores = [[] for _ in range(self._num_classes)]
        merged_targets = [[] for _ in range(self._num_classes)]

        for worker_scores in ap_scores_all:
            for c in range(self._num_classes):
                merged_scores[c].extend(worker_scores[c])

        for worker_targets in ap_targets_all:
            for c in range(self._num_classes):
                merged_targets[c].extend(worker_targets[c])

        self._ap_scores = merged_scores
        self._ap_targets = merged_targets

        return is_main_process()

    def _compute_per_class_ap(self):
        class_ap = np.full(self._num_classes, np.nan, dtype=np.float64)

        for cls_id in range(self._num_classes):
            if len(self._ap_scores[cls_id]) == 0:
                continue

            scores = np.concatenate(self._ap_scores[cls_id])
            targets = np.concatenate(self._ap_targets[cls_id])

            class_ap[cls_id] = binary_average_precision(
                y_true=targets,
                y_score=scores,
            )

        return class_ap

    def _save_per_class_metrics(self, per_class_rows):
        if not self._output_dir:
            return

        PathManager.mkdirs(self._output_dir)

        csv_path = os.path.join(self._output_dir, "per_class_metrics.csv")
        with PathManager.open(csv_path, "w") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "class_id",
                    "class_name",
                    "IoU",
                    "Acc",
                    "AP",
                    "gt_pixels",
                    "pred_pixels",
                    "tp_pixels",
                ],
            )
            writer.writeheader()
            for row in per_class_rows:
                writer.writerow(row)

        json_path = os.path.join(self._output_dir, "per_class_metrics.json")
        with PathManager.open(json_path, "w") as f:
            json.dump(per_class_rows, f, indent=2, ensure_ascii=False)

        logging.info(f"[Per-class metrics] saved to: {csv_path}")
        logging.info(f"[Per-class metrics] saved to: {json_path}")

    def _print_per_class_metrics(self, per_class_rows, mIoU, mAcc, mAP, fwIoU, pAcc):
        logging.info("=" * 110)
        logging.info("Per-class semantic segmentation metrics")
        logging.info(f"{'id':>3}  {'class':<24}  {'IoU':>8}  {'Acc':>8}  {'AP':>8}  {'gt_px':>10}  {'pred_px':>10}")
        logging.info("-" * 110)

        for row in per_class_rows:
            iou_val = row["IoU"]
            acc_val = row["Acc"]
            ap_val = row["AP"]

            iou_str = "nan" if np.isnan(iou_val) else f"{iou_val:.2f}"
            acc_str = "nan" if np.isnan(acc_val) else f"{acc_val:.2f}"
            ap_str = "nan" if np.isnan(ap_val) else f"{ap_val:.2f}"

            logging.info(
                f"{row['class_id']:>3}  "
                f"{row['class_name']:<24}  "
                f"{iou_str:>8}  "
                f"{acc_str:>8}  "
                f"{ap_str:>8}  "
                f"{row['gt_pixels']:>10}  "
                f"{row['pred_pixels']:>10}"
            )

        logging.info("-" * 110)
        logging.info(f"mIoU : {mIoU:.2f}")
        logging.info(f"mAcc : {mAcc:.2f}")
        logging.info(f"mAP  : {mAP:.2f}")
        logging.info(f"fwIoU: {fwIoU:.2f}")
        logging.info(f"pAcc : {pAcc:.2f}")
        logging.info("=" * 110)

    def evaluate(self):
        # 分布式合并；非主进程直接返回 None。
        if not self._merge_distributed_results():
            return None

        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            with PathManager.open(
                os.path.join(self._output_dir, "sem_seg_predictions.json"), "w"
            ) as f:
                f.write(json.dumps(self._predictions))

        conf_matrix = self._conf_matrix.astype(np.float64)

        # 当前混淆矩阵 convention: row=pred, col=gt。
        tp = conf_matrix.diagonal()[:-1]
        pos_pred = conf_matrix[:-1, :-1].sum(axis=1)
        pos_gt = conf_matrix[:-1, :-1].sum(axis=0)
        union = pos_pred + pos_gt - tp

        class_iou = np.full(self._num_classes, np.nan, dtype=np.float64)
        class_acc = np.full(self._num_classes, np.nan, dtype=np.float64)

        valid_iou = union > 0
        valid_acc = pos_gt > 0

        class_iou[valid_iou] = tp[valid_iou] / union[valid_iou]
        class_acc[valid_acc] = tp[valid_acc] / pos_gt[valid_acc]

        class_ap = self._compute_per_class_ap()

        mIoU = float(np.nanmean(class_iou) * 100.0)
        mAcc = float(np.nanmean(class_acc) * 100.0)
        mAP = float(np.nanmean(class_ap) * 100.0)

        class_weights = pos_gt / np.maximum(pos_gt.sum(), 1.0)
        fwIoU = float(np.nansum(class_iou * class_weights) * 100.0)
        pAcc = float(tp.sum() / np.maximum(pos_gt.sum(), 1.0) * 100.0)

        per_class_rows = []
        for cls_id in range(self._num_classes):
            cls_name = (
                self.class_names[cls_id]
                if cls_id < len(self.class_names)
                else f"class_{cls_id}"
            )

            row = {
                "class_id": int(cls_id),
                "class_name": str(cls_name),
                "IoU": float(class_iou[cls_id] * 100.0) if not np.isnan(class_iou[cls_id]) else float("nan"),
                "Acc": float(class_acc[cls_id] * 100.0) if not np.isnan(class_acc[cls_id]) else float("nan"),
                "AP": float(class_ap[cls_id] * 100.0) if not np.isnan(class_ap[cls_id]) else float("nan"),
                "gt_pixels": int(pos_gt[cls_id]),
                "pred_pixels": int(pos_pred[cls_id]),
                "tp_pixels": int(tp[cls_id]),
            }
            per_class_rows.append(row)

        self._save_per_class_metrics(per_class_rows)
        self._print_per_class_metrics(per_class_rows, mIoU, mAcc, mAP, fwIoU, pAcc)

        res = OrderedDict()
        # Detectron2 常用字段
        res["mIoU"] = mIoU
        res["fwIoU"] = fwIoU
        res["mACC"] = mAcc
        res["pACC"] = pAcc

        # 额外字段，便于你查看
        res["mAcc"] = mAcc
        res["pAcc"] = pAcc
        res["mAP"] = mAP

        for cls_id in range(self._num_classes):
            cls_name = (
                self.class_names[cls_id]
                if cls_id < len(self.class_names)
                else f"class_{cls_id}"
            )
            safe_name = str(cls_name).replace(" ", "_")

            iou_val = class_iou[cls_id] * 100.0 if not np.isnan(class_iou[cls_id]) else float("nan")
            acc_val = class_acc[cls_id] * 100.0 if not np.isnan(class_acc[cls_id]) else float("nan")
            ap_val = class_ap[cls_id] * 100.0 if not np.isnan(class_ap[cls_id]) else float("nan")

            res[f"IoU-{safe_name}"] = float(iou_val)
            res[f"ACC-{safe_name}"] = float(acc_val)
            res[f"Acc-{safe_name}"] = float(acc_val)
            res[f"AP-{safe_name}"] = float(ap_val)

        return OrderedDict({"sem_seg": res})



class Trainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to DETR.
    """

    def resume_or_load(self, resume=True):
        """
        与默认行为一致；若 checkpoint 中的 optimizer 参数组与当前模型不一致
        （例如新增 nir_prompter、改 mm_aggregator 等），则仅加载 model 权重并尽量恢复 iteration，
        optimizer / scheduler / AMP scaler 使用当前训练新初始化的状态。
        """
        if not resume:
            return super().resume_or_load(resume=False)
        if not self.checkpointer.has_checkpoint():
            return super().resume_or_load(resume=False)
        try:
            return super().resume_or_load(resume=True)
        except ValueError as e:
            msg = str(e).lower()
            if "parameter groups" not in msg and "param group" not in msg:
                raise
            log = logging.getLogger(__name__)
            path = self.checkpointer.get_checkpoint_file()
            log.warning(
                "Checkpoint optimizer incompatible with current model (param groups changed). "
                "Loading model weights only from %s; optimizer re-initialized. "
                "If you need full resume, train from scratch or use matching architecture.",
                path,
            )
            remaining = self.checkpointer.load(path, checkpointables=[])
            it = None
            tr_sd = remaining.get("trainer")
            if isinstance(tr_sd, dict):
                inner = tr_sd.get("_trainer")
                if isinstance(inner, dict) and "iteration" in inner:
                    it = inner["iteration"]
                elif "iteration" in tr_sd:
                    it = tr_sd["iteration"]
            if it is not None:
                it = int(it)
                self.start_iter = it + 1
                self.iter = it
                self._trainer.iter = it
            return remaining

    # ✅ 关键：强制使用 find_unused_parameters=True
    @classmethod
    def create_ddp_model(cls, model, *, device_ids=None, broadcast_buffers=False):
        return DDP(
            model,
            device_ids=device_ids,
            broadcast_buffers=False,         # 建议 False，避免缓冲区同步
            find_unused_parameters=True      # 直接强制开启，绕过不同版本对 cfg 的读取差异
        )

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if is_main_process():
            logging.info(f"当前数据集 {dataset_name} 的evaluator_type: {evaluator_type}")
        # if evaluator_type in ["sem_seg", "ade20k_panoptic_seg"]:
        #     evaluator_list.append(
        #         SemSegEvaluator(
        #             dataset_name,
        #             distributed=True,
        #             output_dir=output_folder,
        #         )
        #     )
        if evaluator_type in ["sem_seg", "ade20k_panoptic_seg"]:
            evaluator_list.append(
                    CustomSemSegEvaluator(
                        dataset_name,
                            cfg,
                        distributed=True,
                        output_dir=output_folder,
                    )
                )

        if evaluator_type == "sem_seg_background":
            evaluator_list.append(
                VOCbEvaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                )
            )
        if evaluator_type == "coco":
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type in [
            "coco_panoptic_seg",
            "ade20k_panoptic_seg",
            "cityscapes_panoptic_seg",
        ]:
            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
        if evaluator_type == "cityscapes_instance":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesInstanceEvaluator(dataset_name)
        if evaluator_type == "cityscapes_sem_seg":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesSemSegEvaluator(dataset_name)
        if evaluator_type == "cityscapes_panoptic_seg":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            evaluator_list.append(CityscapesSemSegEvaluator(dataset_name))
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_train_loader(cls, cfg):
        # Semantic segmentation dataset mapper
        if cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_semantic":
            mapper = MaskFormerSemanticDatasetMapper(cfg, True)
        elif cfg.INPUT.DATASET_MAPPER_NAME == "multi_modal_mask_former_semantic":
            mapper = MultimodalSemanticDatasetMapper(cfg, True)
        # Panoptic segmentation dataset mapper
        elif cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_panoptic":
            mapper = MaskFormerPanopticDatasetMapper(cfg, True)
        # DETR-style dataset mapper for COCO panoptic segmentation
        elif cfg.INPUT.DATASET_MAPPER_NAME == "detr_panoptic":
            mapper = DETRPanopticDatasetMapper(cfg, True)
        else:
            mapper = None
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        if cfg.INPUT.DATASET_MAPPER_NAME == "multi_modal_mask_former_semantic":
            mapper = MultiModalEvalDatasetMapper(cfg, is_train=False)
        else:
            mapper = DatasetMapper(cfg, is_train=False)

        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                if value in memo:
                    continue
                memo.add(value)
                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                if "clip_model" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.CLIP_MULTIPLIER

                if (
                    "relative_position_bias_table" in module_param_name
                    or "absolute_pos_embed" in module_param_name
                ):
                    print(module_param_name)
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        logger.info("Running inference with test-time augmentation ...")
        model = SemanticSegmentorWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res

    def build_hooks(self):
        hooks = super().build_hooks()
        hooks.append(UnusedParamDebugHook(max_steps=5))
        return hooks


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    # for poly lr schedule
    add_deeplab_config(cfg)
    add_cat_seg_config(cfg)
    # cfg.SEED = SEED

    cfg.MODEL.MULTIMODAL = CN()
    cfg.MODEL.MULTIMODAL.ENABLED = True
    # 添加自定义 SEM_SEG_HEAD 变量
    cfg.MODEL.SEM_SEG_HEAD.ENABLE_HIGH_RES = False
    cfg.MODEL.MULTIMODAL.DINO_EMBED_DIM = 768
    cfg.MODEL.MULTIMODAL.GEO_DIM = 32
    cfg.MODEL.MULTIMODAL.AGGREGATOR_DIM = 32
    cfg.MODEL.MULTIMODAL.MM_RESNET_PRETRAINED = True
    cfg.MODEL.MULTIMODAL.MM_RESNET_WEIGHTS = ""
    cfg.MODEL.MULTIMODAL.MM_RESNET_TRAINABLE = True
    cfg.MODEL.MULTIMODAL.MODALITY_VOCAB = ["event"]
    cfg.MODEL.MULTIMODAL.DINO_NAME = "dinov2_vitb14_reg"
    cfg.MODEL.MULTIMODAL.USE_NIR_PROMPT = False
    cfg.MODEL.MULTIMODAL.USE_MODAL_X_FUSION = False
    cfg.MODEL.MULTIMODAL.X_FUSION_LAYERS = (6, 11)
    cfg.MODEL.MULTIMODAL.X_FUSION_DIM = 0
    cfg.MODEL.MULTIMODAL.X_FUSION_DROP = 0.0
    cfg.MODEL.MULTIMODAL.X_FUSION_INIT_GAMMA = 0.0
    cfg.MODEL.MULTIMODAL.X_IS_SINGLE_CHANNEL = False
    cfg.MODEL.MULTIMODAL.ENABLE_MM_X_INJECT = True
    cfg.MODEL.MULTIMODAL.ENABLE_MM_SR_INJECT = True
    cfg.MODEL.MULTIMODAL.R_AUX_ALPHA_INIT = 0.0
    cfg.MODEL.MULTIMODAL.NIR_PROMPT_CKPT = ""
    cfg.MODEL.MULTIMODAL.NIR_MODALITY_KEY = "nir"
    # 若 NIR_PROMPT_CKPT 为空，会再尝试从 SEM_SEG_HEAD.CACHE_DIR 抽取 nir_prompter.*；仍无则随机初始化并在 CATSeg 中训练
    cfg.MODEL.MULTIMODAL.NIR_PROMPT_FALLBACK_CLIP_CKPT = ""
    cfg.MODEL.MULTIMODAL.DIAG = CN()
    cfg.MODEL.MULTIMODAL.DIAG.ENABLED = False
    cfg.MODEL.MULTIMODAL.DIAG.PERIOD = 50
    cfg.MODEL.MULTIMODAL.DIAG.LOG_GRAD = True
    cfg.MODEL.MULTIMODAL.DIAG.AB_COMPARE = False
    cfg.MODEL.MULTIMODAL.DIAG.AB_PERIOD = 200
    cfg.MODEL.MULTIMODAL.bidirectional_rwkv = False
    cfg.MODEL.MULTIMODAL.bidir_fusion = "mean"

    # 在 merge 之前声明 DDP 节点（若你在 YAML 中写了 DDP.*，可被识别）
    cfg.DDP = CN()
    cfg.DDP.FIND_UNUSED_PARAMETERS = False  # 默认值
    cfg.DDP.BROADCAST_BUFFERS = False  # 建议 False

    # 📌 新增：添加分割可视化保存的配置项
    cfg.TEST.SAVE_SEG_VIS = CN({
        "ENABLED": False,                 # 是否保存分割可视化图
        "OUTPUT_SUBDIR": "seg_visualization-_get_dataset_class_names-2",  # 保存到 OUTPUT_DIR 下的子文件夹
        "ALPHA": 0.65,                   # 兼容旧接口保留；纯色 mask 可视化中不使用
        "DRAW_LABELS": False,             # 是否绘制参考图风格的黑底白字紧凑标签
        "DRAW_BLACK_CONTOUR": True,      # 是否绘制黑色类别边界
        "CONTOUR_THICKNESS": 1,          # 黑色边界粗细
        "MIN_LABEL_AREA": 120,           # 连通区域面积小于该值不绘制文字
        "MAX_LABELS": 18,                # 单张图最多绘制多少个类别文字
        "FONT_SIZE": 20,                 # 类别文字大小
    })
    # 合并配置
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    # 命令行 --seed 的优先级高于 YAML 和 opts。
    # Detectron2 的 default_setup() 会基于 cfg.SEED 为 Python、NumPy、PyTorch
    # 以及各个分布式进程设置随机种子；不同 rank 实际使用 cfg.SEED + rank。
    if args.seed is not None:
        cfg.SEED = int(args.seed)

    # 在 freeze 之前覆盖（可按需保留）
    cfg.DDP.FIND_UNUSED_PARAMETERS = True
    cfg.DDP.BROADCAST_BUFFERS = False

    cfg.freeze()
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="mask_former")
    return cfg


def main(args):
    cfg = setup(args)
    torch.set_float32_matmul_precision("high")

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed used by Detectron2. When specified, it overrides "
            "cfg.SEED from the YAML/options. In distributed training, each "
            "rank uses seed + rank."
        ),
    )
    args = parser.parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )