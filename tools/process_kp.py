import os
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = "/data/zd/dwp/dataset/KPdataset_concise"

SRC_IMAGES_ROOT = os.path.join(ROOT, "images")   # 原始层级结构
SRC_LABEL_DIR   = os.path.join(ROOT, "labels")   # 原始标签（会保留不动）

DST_IMG_DIR     = os.path.join(ROOT, "images_rename")     # 扁平 RGB
DST_NIR_DIR     = os.path.join(ROOT, "nir")               # 扁平 NIR(3ch, 已增强)
DST_TRAINID_DIR = os.path.join(ROOT, "labels_TrainID")    # 扁平 trainId
DST_COLOR_DIR   = os.path.join(ROOT, "labels_color")      # 扁平 color

os.makedirs(DST_IMG_DIR, exist_ok=True)
os.makedirs(DST_NIR_DIR, exist_ok=True)
os.makedirs(DST_TRAINID_DIR, exist_ok=True)
os.makedirs(DST_COLOR_DIR, exist_ok=True)

IGNORE = 255

# -------------------------
# Cityscapes 19 trainId palette (0..18)
# -------------------------
CITYSCAPES19_COLORS = {
    IGNORE: (0, 0, 0),
    0: (128, 64, 128),      # road
    1: (244, 35, 232),      # sidewalk
    2: (70, 70, 70),        # building
    3: (102, 102, 156),     # wall
    4: (190, 153, 153),     # fence
    5: (153, 153, 153),     # pole
    6: (250, 170, 30),      # traffic light
    7: (220, 220, 0),       # traffic sign
    8: (107, 142, 35),      # vegetation
    9: (152, 251, 152),     # terrain
    10: (70, 130, 180),     # sky
    11: (220, 20, 60),      # person
    12: (255, 0, 0),        # rider
    13: (0, 0, 142),        # car
    14: (0, 0, 70),         # truck
    15: (0, 60, 100),       # bus
    16: (0, 80, 100),       # train
    17: (0, 0, 230),        # motorcycle
    18: (119, 11, 32),      # bicycle
}

def convert_to_trainid(label: np.ndarray) -> np.ndarray:
    """
    KP 正确规则：
      - 原始 label: 0..18 == Cityscapes 19类 trainId
      - 原始 label: 19 == void/ignore
    输出:
      - 0..18 保持不变
      - 19 -> 255(ignore)
    """
    if label.ndim != 2:
        label = label[..., 0]
    label = label.astype(np.int64)

    out = np.full(label.shape, IGNORE, dtype=np.uint8)

    valid = (label >= 0) & (label <= 18)
    out[valid] = label[valid].astype(np.uint8)

    bad = ~valid & (label != 19)
    if np.any(bad):
        bad_vals = np.unique(label[bad])
        print(f"[WARN] Found unexpected label ids {bad_vals.tolist()} (set to IGNORE)")

    return out

def colorize(trainid: np.ndarray) -> np.ndarray:
    h, w = trainid.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for tid, rgb in CITYSCAPES19_COLORS.items():
        color[trainid == tid] = rgb
    return color

def parse_label_stem(stem: str):
    """
    stem: set00_V000_I00050
    """
    parts = stem.split("_")
    if len(parts) != 3:
        raise ValueError(f"Unexpected label name format: {stem}")
    return parts[0], parts[1], parts[2]

def find_image_paths(set_name: str, v_name: str, i_name: str):
    """
    images/{set}/{V}/visible/{I}.jpg
    images/{set}/{V}/lwir/{I}.jpg
    """
    vis_path = os.path.join(SRC_IMAGES_ROOT, set_name, v_name, "visible", f"{i_name}.jpg")
    nir_path = os.path.join(SRC_IMAGES_ROOT, set_name, v_name, "lwir",    f"{i_name}.jpg")
    return vis_path, nir_path

# ============================================================
# ★ NIR 输入增强：percentile 线性拉伸（方案 A）
# ============================================================
def save_nir_3ch(
    src_nir_jpg: str,
    dst_nir_path: str,
    p_low: float = 1.0,
    p_high: float = 99.0,
    eps: float = 1e-6,
):
    """
    LWIR/NIR -> 3ch PNG with percentile contrast stretching
    （用于模型输入增强）
    """
    arr = np.array(Image.open(src_nir_jpg))
    if arr.ndim == 3:
        arr = arr.mean(axis=2)

    arr = arr.astype(np.float32)

    lo = np.percentile(arr, p_low)
    hi = np.percentile(arr, p_high)

    if hi - lo < eps:
        out = np.clip(arr, 0, 255)
    else:
        out = (arr - lo) / (hi - lo)
        out = np.clip(out, 0.0, 1.0)
        out = out * 255.0

    out = out.astype(np.uint8)
    nir3 = np.stack([out, out, out], axis=-1)  # H,W,3

    Image.fromarray(nir3, mode="RGB").save(dst_nir_path)

def main():
    label_files = sorted(f for f in os.listdir(SRC_LABEL_DIR) if f.lower().endswith(".png"))

    missing = 0
    for lf in tqdm(label_files, desc="KP reorganize + label convert"):
        stem = os.path.splitext(lf)[0]

        set_name, v_name, i_name = parse_label_stem(stem)
        vis_path, lwir_path = find_image_paths(set_name, v_name, i_name)

        if not os.path.isfile(vis_path) or not os.path.isfile(lwir_path):
            missing += 1
            continue

        # 1) RGB
        dst_rgb = os.path.join(DST_IMG_DIR, stem + ".jpg")
        if not os.path.isfile(dst_rgb):
            shutil.copy2(vis_path, dst_rgb)

        # 2) NIR (增强后)
        dst_nir = os.path.join(DST_NIR_DIR, stem + ".png")
        if not os.path.isfile(dst_nir):
            save_nir_3ch(lwir_path, dst_nir)

        # 3) label -> trainId + color
        lab = np.array(Image.open(os.path.join(SRC_LABEL_DIR, lf)))
        trainid = convert_to_trainid(lab)

        Image.fromarray(trainid).save(os.path.join(DST_TRAINID_DIR, stem + ".png"))
        Image.fromarray(colorize(trainid)).save(os.path.join(DST_COLOR_DIR, stem + ".png"))

    if missing > 0:
        print(f"[WARN] {missing} samples missing visible/lwir file (skipped).")
    print("KP reorganize + labels_TrainID + labels_color + nir(3ch, stretched) done ✔")

if __name__ == "__main__":
    main()
