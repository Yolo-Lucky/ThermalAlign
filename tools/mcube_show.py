import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# =========================================================
# Paths
# =========================================================
ROOT = "/data/zd/data/multimodal_dataset/MCubeSNet_warpped"

RGB_DIR  = os.path.join(ROOT, "rgb")
NIR_DIR  = os.path.join(ROOT, "NIR_warped")
LABC_DIR = os.path.join(ROOT, "train_label_color")

OUT_DIR = os.path.join(ROOT, "data_show_20")
os.makedirs(OUT_DIR, exist_ok=True)

NUM_SAMPLES = 20
SEED = 123
JPG_QUALITY = 90

# =========================================================
# MCubeSNet classes & palette
# =========================================================
MCUBE_CLASSES = [
    "asphalt", "concrete", "metal", "road marking", "fabric, leather",
    "glass", "plaster", "plastic", "rubber", "sand",
    "gravel", "ceramic", "cobblestone", "brick", "grass",
    "wood", "leaf", "water", "human body", "sky",
]

MCUBE_HEX = [
    "#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#8c564b",
    "#7f7f7f", "#bcbd22", "#ff9896", "#17becf", "#aec7e8",
    "#c49c94", "#c5b0d5", "#f7b6d2", "#c7c7c7", "#dbdb8d",
    "#9edae5", "#393b79", "#6b6ecf", "#9c9ede", "#637939",
]

def hex_to_rgb(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

MCUBE_COLORS = [hex_to_rgb(h) for h in MCUBE_HEX]

# =========================================================
# Utils
# =========================================================
def is_img(fn):
    fn = fn.lower()
    return fn.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

def open_rgb(path):
    return Image.open(path).convert("RGB")

def open_nir_vis(path, p_low=1.0, p_high=99.0, eps=1e-6):
    """
    NIR 可视化（percentile 拉伸）
    """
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
        out = np.clip(out, 0, 1) * 255

    out = out.astype(np.uint8)
    nir3 = np.stack([out, out, out], axis=-1)
    return Image.fromarray(nir3, mode="RGB")

def hconcat_resize(imgs):
    h = min(im.height for im in imgs)
    resized = []
    for im in imgs:
        if im.height != h:
            new_w = int(round(im.width * (h / im.height)))
            im = im.resize((new_w, h), Image.BILINEAR)
        resized.append(im)

    total_w = sum(im.width for im in resized)
    out = Image.new("RGB", (total_w, h), (255, 255, 255))
    x = 0
    for im in resized:
        out.paste(im, (x, 0))
        x += im.width
    return out

# =========================================================
# Legend
# =========================================================
def make_legend_panel(height, box=18, pad=10, col_gap=16, row_gap=6, font_size=15):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    line_h = max(box, font_size) + row_gap
    rows_per_col = max(1, (height - 2 * pad) // line_h)
    n = len(MCUBE_CLASSES)
    n_cols = int(np.ceil(n / rows_per_col))

    text_w = max(140, int(max(len(s) for s in MCUBE_CLASSES) * font_size * 0.6))
    col_w = box + 8 + text_w
    width = pad * 2 + n_cols * col_w + (n_cols - 1) * col_gap

    panel = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(panel)

    draw.text((pad, pad // 2), "Legend (MCubeSNet SS)", fill=(0, 0, 0), font=font)

    x0 = pad
    y0 = pad + int(1.5 * line_h)

    for i, (name, rgb) in enumerate(zip(MCUBE_CLASSES, MCUBE_COLORS)):
        col = i // rows_per_col
        row = i % rows_per_col

        x = x0 + col * (col_w + col_gap)
        y = y0 + row * line_h

        draw.rectangle([x, y, x + box, y + box], fill=rgb, outline=(0, 0, 0))
        draw.text((x + box + 8, y), f"{i}: {name}", fill=(0, 0, 0), font=font)

    return panel

# =========================================================
# Main
# =========================================================
def main():
    base_files = []
    for dirpath, _, filenames in os.walk(LABC_DIR):
        for f in filenames:
            if is_img(f):
                base_files.append(os.path.join(dirpath, f))

    if len(base_files) == 0:
        raise RuntimeError("No train_label_color images found")

    random.seed(SEED)
    random.shuffle(base_files)
    picked = base_files[:NUM_SAMPLES]

    saved = 0
    for labc_path in tqdm(picked, desc="Saving MCubeSNet show_20"):
        rel = os.path.relpath(labc_path, LABC_DIR)
        stem, _ = os.path.splitext(rel)

        rgb_path = None
        nir_path = None
        for ext in [".jpg", ".png", ".jpeg", ".bmp"]:
            p = os.path.join(RGB_DIR, stem + ext)
            if os.path.isfile(p):
                rgb_path = p
                break
        for ext in [".jpg", ".png", ".jpeg", ".bmp"]:
            p = os.path.join(NIR_DIR, stem + ext)
            if os.path.isfile(p):
                nir_path = p
                break

        if rgb_path is None or nir_path is None:
            continue

        rgb  = open_rgb(rgb_path)
        nir  = open_nir_vis(nir_path)
        labc = open_rgb(labc_path)

        merged = hconcat_resize([rgb, nir, labc])
        legend = make_legend_panel(merged.height)

        final = hconcat_resize([merged, legend])

        out_path = os.path.join(OUT_DIR, os.path.basename(stem) + ".jpg")
        final.save(out_path, quality=JPG_QUALITY)
        saved += 1

    print(f"Done ✔ Saved {saved}/{NUM_SAMPLES} visualizations to:")
    print(f"  {OUT_DIR}")

if __name__ == "__main__":
    main()
