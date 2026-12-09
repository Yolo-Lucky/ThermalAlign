import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# ------------------------------------------------
# 路径配置
# ------------------------------------------------
ROOT = Path("/leonardo_work/IscrC_GenAdapt/datasets/DELIVER/DELIVER")
SRC_SEM_DIR = ROOT / "semantic"                 # 原始标签
DST_SEM_DIR = ROOT / "semantic_22"              # 新的 22 类灰度标签
DST_COLOR_DIR = ROOT / "semantic_22_color"      # 新的 22 类彩色可视化

DST_SEM_DIR.mkdir(parents=True, exist_ok=True)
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

IGNORE_LABEL = 255


# ------------------------------------------------
# raw → class_idx (严格模拟官方逻辑)
# raw: PNG 第 0 通道
# class_idx: {-1, 0..24}
# ------------------------------------------------
def raw_to_class_idx(raw: np.ndarray) -> np.ndarray:
    """
    官方 dataloader:
        label = io.read_image(lbl_path)[0,...]
        label[label == 255] = 0
        label -= 1
    """
    if raw.ndim != 2:
        raise ValueError(f"Expect 2D raw label, got {raw.shape}")

    tmp = raw.astype(np.int16).copy()
    tmp[tmp == 255] = 0
    tmp = tmp - 1   # 1..25 -> 0..24, 255 -> -1, 0 -> -1(如果有的话)

    bad = (tmp < -1) | (tmp > 24)
    if np.any(bad):
        vals = np.unique(tmp[bad])
        print(f"[Warning] Found unexpected class_idx after shift: {vals}")

    return tmp  # int16


# ------------------------------------------------
# class_idx → new_label (0..21, 255)
# 去掉 Other(2)、Static(18)、Dynamic(19)
# ------------------------------------------------
# old class_idx(0..24) -> new_id(0..21 or 255)
OLDIDX2NEWIDX = {
    0: 0,   # Building
    1: 1,   # Fence
    2: IGNORE_LABEL,   # Other -> ignore
    3: 2,   # Pedestrian
    4: 3,   # Pole
    5: 4,   # RoadLine
    6: 5,   # Road
    7: 6,   # SideWalk
    8: 7,   # Vegetation
    9: 8,   # Cars
    10: 9,  # Wall
    11: 10, # TrafficSign
    12: 11, # Sky
    13: 12, # Ground
    14: 13, # Bridge
    15: 14, # RailTrack
    16: 15, # GroundRail
    17: 16, # TrafficLight
    18: IGNORE_LABEL,  # Static -> ignore
    19: IGNORE_LABEL,  # Dynamic -> ignore
    20: 17, # Water
    21: 18, # Terrain
    22: 19, # TwoWheeler
    23: 20, # Bus
    24: 21, # Truck
}

def class_idx_to_new_label(class_idx: np.ndarray) -> np.ndarray:
    """
    输入：class_idx ∈ {-1, 0..24}
    输出：new_label ∈ {0..21, 255}
    """
    if class_idx.ndim != 2:
        raise ValueError(f"class_idx must be 2D, got {class_idx.shape}")

    h, w = class_idx.shape
    new_label = np.full((h, w), IGNORE_LABEL, dtype=np.uint8)

    # -1 (原 ignore) 保持 255
    for old_idx, new_idx in OLDIDX2NEWIDX.items():
        mask = (class_idx == old_idx)
        if new_idx == IGNORE_LABEL:
            new_label[mask] = IGNORE_LABEL
        else:
            new_label[mask] = new_idx

    return new_label


# ------------------------------------------------
# 构建 22 类 NEW_PALETTE：new_id 对应原 old_idx 的颜色
# ------------------------------------------------
def build_new_palette():
    # 反查 new_id -> old_idx，按 new_id 排序
    inverse = sorted(
        [(old, new) for old, new in OLDIDX2NEWIDX.items() if new != IGNORE_LABEL],
        key=lambda x: x[1]
    )
    preserved_old_ids = [old for old, _ in inverse]
    new_palette = np.array([PALETTE[old] for old in preserved_old_ids], dtype=np.uint8)

    print("New ID mapping (22 classes):")
    for old, new in inverse:
        print(f"  new {new:2d} <- old {old:2d} ({CLASSES[old]})  color={PALETTE[old].tolist()}")

    return new_palette

NEW_PALETTE = build_new_palette()


# ------------------------------------------------
# new_label (0..21,255) → RGB 彩色图
# ------------------------------------------------
def colorize_new_label(new_label: np.ndarray) -> np.ndarray:
    h, w = new_label.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    ignore_mask = (new_label == IGNORE_LABEL)
    color_img[ignore_mask] = (0, 0, 0)

    fg_mask = ~ignore_mask
    if np.any(fg_mask):
        ids = new_label[fg_mask].astype(np.int32)
        bad = (ids < 0) | (ids >= len(NEW_PALETTE))
        if np.any(bad):
            vals = np.unique(ids[bad])
            print(f"[Warning] new_label out of NEW_PALETTE range: {vals}")
            ids = np.clip(ids, 0, len(NEW_PALETTE) - 1)
        color_img[fg_mask] = NEW_PALETTE[ids]

    return color_img


# ------------------------------------------------
# 单个文件处理
# ------------------------------------------------
def process_one_label(src_path: Path):
    rel_path = src_path.relative_to(SRC_SEM_DIR)

    with Image.open(src_path) as img:
        arr = np.array(img, dtype=np.uint8)

    # 和官方一样，只用第 0 通道作为语义 ID 来源
    if arr.ndim == 3:
        raw = arr[..., 0]
    elif arr.ndim == 2:
        raw = arr
    else:
        raise ValueError(f"Unexpected label shape {arr.shape} at {src_path}")

    # 1) raw → class_idx (官方风格)
    class_idx = raw_to_class_idx(raw)

    # 2) class_idx → new_label (0..21,255)
    new_label = class_idx_to_new_label(class_idx)

    # 保存新的 22 类灰度标签
    dst_label_path = DST_SEM_DIR / rel_path
    dst_label_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(new_label).save(dst_label_path)

    # 保存 22 类彩色可视化
    color_img = colorize_new_label(new_label)
    dst_color_path = DST_COLOR_DIR / rel_path
    dst_color_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(color_img, mode="RGB").save(dst_color_path, quality=95)


# ------------------------------------------------
# 主函数
# ------------------------------------------------
def main():
    exts = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    label_files = []
    for ext in exts:
        label_files.extend(SRC_SEM_DIR.rglob(ext))

    label_files = sorted(label_files)
    print(f"Found {len(label_files)} label files in {SRC_SEM_DIR}")

    for p in tqdm(label_files, desc="Processing DELIVER → 22 classes"):
        process_one_label(p)


if __name__ == "__main__":
    main()
