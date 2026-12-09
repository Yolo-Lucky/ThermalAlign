# mfnet_label_process_and_split_nir.py
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# -------------------------
# 路径配置
# -------------------------
ROOT = "/data1/dwp/data/MSRS/train"

SRC_LABEL_DIR = os.path.join(ROOT, "labels")          # 原始 0..8
SRC_IMAGE_DIR = os.path.join(ROOT, "images")          # 4通道 PNG: RGB + NIR

TRAINID_DIR   = os.path.join(ROOT, "label_trainid")   # 输出 255 / 0..7
COLOR_DIR     = os.path.join(ROOT, "label_color")     # RGB 可视化
NIR_DIR       = os.path.join(ROOT, "nir")              # ★ 3通道 NIR

os.makedirs(TRAINID_DIR, exist_ok=True)
os.makedirs(COLOR_DIR, exist_ok=True)
os.makedirs(NIR_DIR, exist_ok=True)

IGNORE_LABEL = 255

# -------------------------
# 官方 visual(jpg) 反推得到的主色 (trainId: 0..7)
# -------------------------
TRAINID_TO_COLOR = {
    IGNORE_LABEL: (0, 0, 0),        # ignore / background

    0: (66, 0, 128),                # car
    1: (64, 64, 2),                 # person
    2: (0, 128, 193),               # bike
    3: (0, 0, 192),                 # curve
    4: (127, 128, 0),               # car_stop
    5: (65, 63, 128),               # guardrail
    6: (192, 128, 128),             # color_cone
    7: (192, 64, 0),                # bump
}

def process_label(label_path: str, save_name: str):
    """0 -> 255(ignore), 1..8 -> 0..7"""
    lab = np.array(Image.open(label_path), dtype=np.uint8)

    trainid = np.full(lab.shape, IGNORE_LABEL, dtype=np.uint8)
    mask = lab > 0
    trainid[mask] = lab[mask] - 1

    Image.fromarray(trainid).save(os.path.join(TRAINID_DIR, save_name))

    # color label
    h, w = trainid.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for tid, rgb in TRAINID_TO_COLOR.items():
        color[trainid == tid] = rgb

    Image.fromarray(color).save(os.path.join(COLOR_DIR, save_name))


def process_nir(image_path: str, save_name: str):
    """
    从 4 通道 image 中提取第 4 通道 (NIR)，
    保存为 3 通道 8-bit PNG（R=G=B=NIR）
    """
    img = Image.open(image_path)

    # 强制 RGBA，确保 4 通道
    img_rgba = img.convert("RGBA")
    arr = np.array(img_rgba)  # H, W, 4

    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(
            f"[MFNet] Expect 4-channel image (RGB+NIR), "
            f"got shape={arr.shape}, mode={img.mode}, path={image_path}"
        )

    nir = arr[:, :, 3].astype(np.uint8)  # (H, W)

    # ★ 关键：复制成 3 通道
    nir_3ch = np.stack([nir, nir, nir], axis=-1)  # (H, W, 3)

    Image.fromarray(nir_3ch, mode="RGB").save(
        os.path.join(NIR_DIR, save_name)
    )


if __name__ == "__main__":
    files = sorted([f for f in os.listdir(SRC_LABEL_DIR) if f.lower().endswith(".png")])

    for fn in tqdm(files, desc="Processing MFNet labels + NIR (3ch)"):
        # label
        process_label(os.path.join(SRC_LABEL_DIR, fn), fn)

        # nir
        img_path = os.path.join(SRC_IMAGE_DIR, fn)
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"[MFNet] image not found: {img_path}")
        process_nir(img_path, fn)

    print("MFNet label_trainid + label_color + nir(3ch) done ✔")
