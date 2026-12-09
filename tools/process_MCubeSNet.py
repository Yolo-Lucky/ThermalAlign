import os
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = "/data/zd/data/multimodal_dataset/MCubeSNet_warpped"

SS_DIR = os.path.join(ROOT, "SS")  # semantic annotation (ID mask)
OUT_TRAINID_DIR = os.path.join(ROOT, "train_label")
OUT_COLOR_DIR = os.path.join(ROOT, "train_label_color")

os.makedirs(OUT_TRAINID_DIR, exist_ok=True)
os.makedirs(OUT_COLOR_DIR, exist_ok=True)

IGNORE = 255

# --------------------------------------------------
# 类别调色板（ID -> RGB），按 0..19
# --------------------------------------------------
LABEL_COLORS_NEW_EN = {
    0: "#2ca02c",   # asphalt
    1: "#1f77b4",   # concrete
    2: "#ff7f0e",   # metal
    3: "#d62728",   # road marking
    4: "#8c564b",   # fabric, leather
    5: "#7f7f7f",   # glass
    6: "#bcbd22",   # plaster
    7: "#ff9896",   # plastic
    8: "#17becf",   # rubber
    9: "#aec7e8",   # sand
    10: "#c49c94",  # gravel
    11: "#c5b0d5",  # ceramic
    12: "#f7b6d2",  # cobblestone
    13: "#c7c7c7",  # brick
    14: "#dbdb8d",  # grass
    15: "#9edae5",  # wood
    16: "#393b79",  # leaf
    17: "#6b6ecf",  # water
    18: "#9c9ede",  # human body
    19: "#637939",  # sky
}

def hex_to_rgb(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

ID_TO_RGB = {k: hex_to_rgb(v) for k, v in LABEL_COLORS_NEW_EN.items()}
ID_TO_RGB[IGNORE] = (0, 0, 0)

def is_image_file(fn: str) -> bool:
    fn = fn.lower()
    return fn.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

def main():
    ss_files = []
    for dirpath, _, filenames in os.walk(SS_DIR):
        for f in filenames:
            if is_image_file(f):
                ss_files.append(os.path.join(dirpath, f))
    ss_files = sorted(ss_files)

    if len(ss_files) == 0:
        raise RuntimeError(f"No SS files found under {SS_DIR}")

    bad_pixel_count = 0
    total_pixel_count = 0

    for ss_path in tqdm(ss_files, desc="MCubeSNet SS -> train_label"):
        rel = os.path.relpath(ss_path, SS_DIR)
        stem, _ = os.path.splitext(rel)

        out_tid_path = os.path.join(OUT_TRAINID_DIR, stem + ".png")
        out_col_path = os.path.join(OUT_COLOR_DIR, stem + ".png")

        os.makedirs(os.path.dirname(out_tid_path), exist_ok=True)
        os.makedirs(os.path.dirname(out_col_path), exist_ok=True)

        # -------------------------
        # 读取 SS（ID mask）
        # -------------------------
        ss = np.array(Image.open(ss_path))

        # 如果是 RGB，取单通道
        if ss.ndim == 3:
            ss = ss[..., 0]

        ss = ss.astype(np.int64)

        trainid = np.full(ss.shape, IGNORE, dtype=np.uint8)

        valid = (ss >= 0) & (ss <= 19)
        trainid[valid] = ss[valid].astype(np.uint8)

        bad_pixel_count += int(np.sum(~valid))
        total_pixel_count += ss.size

        Image.fromarray(trainid).save(out_tid_path)

        # -------------------------
        # 上色
        # -------------------------
        h, w = trainid.shape
        color = np.zeros((h, w, 3), dtype=np.uint8)
        for cid, rgb in ID_TO_RGB.items():
            color[trainid == cid] = rgb

        Image.fromarray(color).save(out_col_path)

    ratio = bad_pixel_count / max(total_pixel_count, 1)
    print("Done ✔ MCubeSNet train_label + train_label_color generated.")
    print(f"[Stats] IGNORE pixels: {bad_pixel_count}/{total_pixel_count} = {ratio:.4%}")

if __name__ == "__main__":
    main()
