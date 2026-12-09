import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# =========================================================
# Paths
# =========================================================
SRC_ROOT = "/data/zd/data/multimodal_dataset/MCubeSNet"
DST_ROOT = "/data/zd/data/multimodal_dataset/MCubeSNet_warpped"

RGB_DIR  = os.path.join(SRC_ROOT, "rgb")
SS_DIR   = os.path.join(SRC_ROOT, "GT")
NIR_DIR  = os.path.join(SRC_ROOT, "NIR_warped")
MASK_DIR = os.path.join(SRC_ROOT, "NIR_warped_mask")

DST_RGB_DIR = os.path.join(DST_ROOT, "rgb")
DST_SS_DIR  = os.path.join(DST_ROOT, "SS")
DST_NIR_DIR = os.path.join(DST_ROOT, "NIR")   # ★ 新目录名

os.makedirs(DST_RGB_DIR, exist_ok=True)
os.makedirs(DST_SS_DIR, exist_ok=True)
os.makedirs(DST_NIR_DIR, exist_ok=True)

# =========================================================
# Utils
# =========================================================
def is_image(fn: str):
    fn = fn.lower()
    return fn.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

# -------------------------
# NIR 可视化（percentile 拉伸）
# -------------------------
def open_nir_vis(path, p_low=1.0, p_high=99.0, eps=1e-6):
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.float32)

    lo = np.percentile(arr, p_low)
    hi = np.percentile(arr, p_high)

    if hi - lo < eps:
        out = np.clip(arr, 0, 255)
    else:
        out = (arr - lo) / (hi - lo)
        out = np.clip(out, 0.0, 1.0) * 255.0

    out = out.astype(np.uint8)
    nir3 = np.stack([out, out, out], axis=-1)
    return Image.fromarray(nir3, mode="RGB")

# -------------------------
# 从 NIR 推断有效 bbox（黑边裁剪）
# -------------------------
def get_valid_bbox_from_nir(
    nir: np.ndarray,
    black_thresh: int = 2,
    min_ratio: float = 0.98,
):
    """
    nir: H,W or H,W,3
    返回: (ymin, ymax, xmin, xmax) 或 None
    """
    if nir.ndim == 3:
        nir = nir.mean(axis=2)

    nir = nir.astype(np.uint8)
    H, W = nir.shape

    is_black = nir <= black_thresh
    row_black_ratio = is_black.mean(axis=1)
    col_black_ratio = is_black.mean(axis=0)

    top = 0
    while top < H and row_black_ratio[top] >= min_ratio:
        top += 1

    bottom = H - 1
    while bottom >= 0 and row_black_ratio[bottom] >= min_ratio:
        bottom -= 1

    left = 0
    while left < W and col_black_ratio[left] >= min_ratio:
        left += 1

    right = W - 1
    while right >= 0 and col_black_ratio[right] >= min_ratio:
        right -= 1

    if top >= bottom or left >= right:
        return None

    return top, bottom + 1, left, right + 1

# -------------------------
# 普通裁剪保存（RGB / SS）
# -------------------------
def crop_and_save(src_path, dst_path, bbox):
    img = Image.open(src_path)
    img = img.crop((bbox[2], bbox[0], bbox[3], bbox[1]))
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    img.save(dst_path)

# -------------------------
# NIR：裁剪 + 可视化 + 保存 3ch
# -------------------------
def crop_and_save_nir_vis(src_path, dst_path, bbox):
    nir_vis = open_nir_vis(src_path)
    nir_vis = nir_vis.crop((bbox[2], bbox[0], bbox[3], bbox[1]))
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    nir_vis.save(dst_path)

# =========================================================
# Main
# =========================================================
def main():
    mask_files = []
    for dirpath, _, filenames in os.walk(MASK_DIR):
        for f in filenames:
            if is_image(f):
                mask_files.append(os.path.join(dirpath, f))

    mask_files = sorted(mask_files)
    if len(mask_files) == 0:
        raise RuntimeError("No NIR_warped_mask files found.")

    skipped = 0

    for mask_path in tqdm(mask_files, desc="Cropping MCubeSNet by NIR"):
        rel = os.path.relpath(mask_path, MASK_DIR)
        stem, ext = os.path.splitext(rel)

        rgb_path = os.path.join(RGB_DIR, stem + ext)
        ss_path  = os.path.join(SS_DIR,  stem + ext)
        nir_path = os.path.join(NIR_DIR, stem + ext)

        if not (os.path.isfile(rgb_path) and os.path.isfile(ss_path) and os.path.isfile(nir_path)):
            skipped += 1
            continue

        nir_raw = np.array(Image.open(nir_path))
        bbox = get_valid_bbox_from_nir(nir_raw)

        if bbox is None:
            skipped += 1
            continue

        crop_and_save(rgb_path, os.path.join(DST_RGB_DIR, rel), bbox)
        crop_and_save(ss_path,  os.path.join(DST_SS_DIR,  rel), bbox)
        crop_and_save_nir_vis(
            nir_path,
            os.path.join(DST_NIR_DIR, stem + ".png"),
            bbox,
        )

    print("Done ✔ MCubeSNet cropped & NIR visualized")
    if skipped > 0:
        print(f"[WARN] Skipped {skipped} samples due to missing files or empty bbox.")

if __name__ == "__main__":
    main()
