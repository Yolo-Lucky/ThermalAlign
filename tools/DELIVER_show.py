import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# ------------------------------------------------
# 路径配置（按你的DELIVER路径改）
# ------------------------------------------------
ROOT = Path("/leonardo_work/IscrC_GenAdapt/datasets/DELIVER/DELIVER")
SRC_SEM_DIR = ROOT / "semantic"                 # 原始标签
DST_COLOR_DIR = ROOT / "semantic_color_25"      # 原生25类彩色可视化

DST_COLOR_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------
# 官方类别与调色板 (class_idx 0..24)
# ------------------------------------------------
CLASSES = [
    "Building", "Fence", "Other", "Pedestrian", "Pole",
    "RoadLine", "Road", "SideWalk", "Vegetation", "Cars",
    "Wall", "TrafficSign", "Sky", "Ground", "Bridge",
    "RailTrack", "GroundRail", "TrafficLight", "Static",
    "Dynamic", "Water", "Terrain", "TwoWheeler", "Bus", "Truck"
]

PALETTE = np.array([
    [70, 70, 70],
    [100, 40, 40],
    [55, 90, 80],
    [220, 20, 60],
    [153, 153, 153],
    [157, 234, 50],
    [128, 64, 128],
    [244, 35, 232],
    [107, 142, 35],
    [0, 0, 142],
    [102, 102, 156],
    [220, 220, 0],
    [70, 130, 180],
    [81, 0, 81],
    [150, 100, 100],
    [230, 150, 140],
    [180, 165, 180],
    [250, 170, 30],
    [110, 190, 160],
    [170, 120, 50],
    [45, 60, 150],
    [145, 170, 100],
    [0, 0, 230],
    [0, 60, 100],
    [0, 0, 70],
], dtype=np.uint8)

IGNORE_COLOR = np.array([0, 0, 0], dtype=np.uint8)  # 原 dataloader 里的 -1，我们这里涂黑


def raw_to_class_idx(raw: np.ndarray) -> np.ndarray:
    """
    模拟官方 dataloader 对标签的处理：
        label = io.read_image(lbl_path)[0,...]
        label[label == 255] = 0
        label -= 1
    输入:
        raw: (H, W)，PNG第0通道读出来的原始ID
    输出:
        class_idx: (H, W)，取值 ∈ {-1, 0..24}
    """
    tmp = raw.astype(np.int16).copy()
    tmp[tmp == 255] = 0
    tmp = tmp - 1  # 1..25 -> 0..24, 255 -> -1

    # 理论上 tmp ∈ {-1, 0..24}
    bad = (tmp < -1) | (tmp > 24)
    if np.any(bad):
        vals = np.unique(tmp[bad])
        print(f"[Warning] Found unexpected class_idx after shift: {vals}")

    return tmp


def colorize_class_idx(class_idx: np.ndarray) -> np.ndarray:
    """
    输入:
        class_idx: (H, W)，取值 ∈ {-1, 0..24}
    输出:
        color_img: (H, W, 3)，RGB可视化
    """
    h, w = class_idx.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    ignore_mask = (class_idx < 0)
    color_img[ignore_mask] = IGNORE_COLOR

    fg_mask = ~ignore_mask
    if np.any(fg_mask):
        ids = class_idx[fg_mask].astype(np.int32)
        bad = (ids < 0) | (ids >= len(PALETTE))
        if np.any(bad):
            vals = np.unique(ids[bad])
            print(f"[Warning] class_idx out of PALETTE range: {vals}")
            ids = np.clip(ids, 0, len(PALETTE) - 1)
        color_img[fg_mask] = PALETTE[ids]

    return color_img


def process_one_label(src_path: Path):
    rel_path = src_path.relative_to(SRC_SEM_DIR)

    with Image.open(src_path) as img:
        arr = np.array(img, dtype=np.uint8)

    # 官方是 io.read_image(...)[0,...]，也就是只取第0通道
    if arr.ndim == 3:
        raw = arr[..., 0]
    elif arr.ndim == 2:
        raw = arr
    else:
        raise ValueError(f"Unexpected label shape {arr.shape} at {src_path}")

    class_idx = raw_to_class_idx(raw)
    color_img = colorize_class_idx(class_idx)

    dst_color_path = DST_COLOR_DIR / rel_path
    dst_color_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(color_img, mode="RGB").save(dst_color_path, quality=20)


def main():
    exts = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    label_files = []
    for ext in exts:
        label_files.extend(SRC_SEM_DIR.rglob(ext))

    label_files = sorted(label_files)
    print(f"Found {len(label_files)} label files in {SRC_SEM_DIR}")

    for p in tqdm(label_files, desc="Visualizing DELIVER labels (25 classes)"):
        process_one_label(p)


if __name__ == "__main__":
    main()
