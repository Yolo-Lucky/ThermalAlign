import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# -----------------------
# 路径配置
# -----------------------
ROOT = Path("/data/zd/dwp/dataset")
SRC_LABEL_DIR = ROOT / "Label"
DST_LABEL_DIR = ROOT / "train_label"
DST_COLOR_DIR = ROOT / "train_label_color"

DST_LABEL_DIR.mkdir(parents=True, exist_ok=True)
DST_COLOR_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------
# FMB 颜色表（BGR / RGB均可，这里用RGB）
# -----------------------
FMB_COLORS = [
    (0, 0, 0),           # background
    (179, 228, 228),     # road
    (181, 57, 133),      # sidewalk
    (67, 162, 177),      # building
    (200, 178, 50),      # lamp
    (132, 45, 199),      # sign
    (66, 172, 84),       # vegetation
    (179, 73, 79),       # sky
    (76, 99, 166),       # person
    (66, 121, 253),      # car
    (137, 165, 91),      # truck
    (155, 97, 152),      # bus
    (105, 153, 140),     # motocycle
    (222, 215, 158),     # bicycle
    (135, 113, 90),      # pole
]
FMB_COLORS_NP = np.array(FMB_COLORS, dtype=np.uint8)  # [15, 3]


def remap_label(old_label: np.ndarray) -> np.ndarray:
    """
    输入：old_label, uint8, 取值 0~14（原FMB标签）
    输出：new_label, uint8
        - 原 0 (background) -> 255
        - 原 1~14 -> 0~13 (即 new = old - 1)
    """
    new_label = np.full_like(old_label, 255, dtype=np.uint8)

    mask_fg = (old_label >= 1) & (old_label <= 14)
    new_label[mask_fg] = old_label[mask_fg] - 1

    # 可选：检查是否有越界的值
    unknown_mask = ~((old_label >= 0) & (old_label <= 14))
    if np.any(unknown_mask):
        vals = np.unique(old_label[unknown_mask])
        print(f"[Warning] Found unexpected label IDs: {vals}")

    return new_label


def colorize_label(new_label: np.ndarray) -> np.ndarray:
    """
    输入：new_label, uint8
        - 背景: 255
        - 前景类: 0~13
    输出：color_img, uint8, [H, W, 3] RGB
        颜色映射规则：
        - new_label == 255 -> FMB_COLORS[0]
        - new_label == k (0~13) -> FMB_COLORS[k+1]
    """
    h, w = new_label.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    # 背景
    bg_mask = (new_label == 255)
    color_img[bg_mask] = FMB_COLORS_NP[0]  # background color

    # 前景
    fg_mask = ~bg_mask
    if np.any(fg_mask):
        idx = new_label[fg_mask].astype(np.int32)  # 0~13
        # 对应 palette index = 原classID = newID+1
        color_img[fg_mask] = FMB_COLORS_NP[idx + 1]

    return color_img


def process_one_label(path: Path):
    # 读灰度标签
    with Image.open(path) as img:
        label = np.array(img, dtype=np.uint8)

    # 映射ID
    new_label = remap_label(label)

    # 保存新的灰度标签
    dst_label_path = DST_LABEL_DIR / path.name
    Image.fromarray(new_label, mode="L").save(dst_label_path)

    # 生成彩色可视化
    color_img = colorize_label(new_label)
    dst_color_path = DST_COLOR_DIR / path.name
    Image.fromarray(color_img, mode="RGB").save(dst_color_path, quality=95)


def main():
    # 默认按常见的扩展名搜索
    exts = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    label_files = []
    for ext in exts:
        label_files.extend(SRC_LABEL_DIR.glob(ext))

    label_files = sorted(label_files)
    print(f"Found {len(label_files)} label files in {SRC_LABEL_DIR}")

    for p in tqdm(label_files, desc="Processing FMB labels"):
        process_one_label(p)


if __name__ == "__main__":
    main()
