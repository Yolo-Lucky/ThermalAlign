# SUNRGBD_show.py
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# =========================================================
# Paths
# =========================================================
ROOT = "/data/zd/dwp/dataset/SUNRGBD"

RGB_DIR   = os.path.join(ROOT, "RGB")
DEPTH_DIR = os.path.join(ROOT, "Depth")
LABEL_DIR = os.path.join(ROOT, "labels_trainid")

OUT_DIR = os.path.join(ROOT, "data_show_20")
os.makedirs(OUT_DIR, exist_ok=True)

NUM_SAMPLES = 20
SEED = 123
JPG_QUALITY = 20

IGNORE = 255

# =========================================================
# SUNRGBD 37-class palette
# =========================================================
SUNRGBD_37_PALETTE = [
    [255, 0, 0],      # 0 bed
    [0, 255, 0],      # 1 chair
    [0, 0, 255],      # 2 table
    [255, 255, 0],    # 3 sofa
    [255, 0, 255],    # 4 bookshelf
    [0, 255, 255],    # 5 television
    [128, 0, 0],      # 6 desk
    [0, 128, 0],      # 7 dresser
    [0, 0, 128],      # 8 nightstand
    [128, 128, 0],    # 9 lamp
    [128, 0, 128],    # 10 bathtub
    [0, 128, 128],    # 11 toilet
    [64, 0, 0],       # 12 sink
    [0, 64, 0],       # 13 refrigerator
    [0, 0, 64],       # 14 oven
    [64, 64, 0],      # 15 microwave
    [64, 0, 64],      # 16 dishwasher
    [0, 64, 64],      # 17 door
    [192, 0, 0],      # 18 window
    [0, 192, 0],      # 19 picture
    [0, 0, 192],      # 20 curtain
    [192, 192, 0],    # 21 floor_mat
    [192, 0, 192],    # 22 clothes
    [0, 192, 192],    # 23 ceiling
    [96, 96, 96],     # 24 wall
    [160, 82, 45],    # 25 floor
    [255, 165, 0],    # 26 cabinet
    [255, 215, 0],    # 27 counter
    [173, 216, 230],  # 28 shower_curtain
    [75, 0, 130],     # 29 whiteboard
    [240, 230, 140],  # 30 person
    [255, 192, 203],  # 31 paper
    [70, 130, 180],   # 32 blinds
    [244, 164, 96],   # 33 stairs
    [46, 139, 87],    # 34 railing
    [255, 255, 255], # 35 other
]

SUNRGBD_CLASS_NAMES = [
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "blinds",
    "desk",
    "shelves",
    "curtain",
    "dresser",
    "pillow",
    "mirror",
    "floor_mat",
    "clothes",
    "ceiling",
    "books",
    "fridge",
    "tv",
    "paper",
    "towel",
    "shower_curtain",
    "box",
    "whiteboard",
    "person",
    "night_stand",
    "toilet",
    "sink",
    "lamp",
    "bathtub",
    "bag",
]

# =========================================================
# Utils
# =========================================================
def is_image(fn: str):
    return fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

def open_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def open_depth_vis(path: str, p_low=1.0, p_high=99.0, eps=1e-6) -> Image.Image:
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
    depth3 = np.stack([out, out, out], axis=-1)
    return Image.fromarray(depth3, mode="RGB")

def colorize_label(label: np.ndarray) -> Image.Image:
    if label.ndim != 2:
        label = label[..., 0]
    h, w = label.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, rgb in enumerate(SUNRGBD_37_PALETTE):
        color[label == cid] = rgb
    color[label == IGNORE] = (0, 0, 0)
    return Image.fromarray(color, mode="RGB")

def hconcat_resize(imgs):
    h = min(im.height for im in imgs)
    resized = []
    for im in imgs:
        if im.height != h:
            new_w = int(round(im.width * (h / im.height)))
            im = im.resize((new_w, h), Image.BILINEAR)
        resized.append(im)
    total_w = sum(im.width for im in resized)
    out = Image.new("RGB", (total_w, h))
    x = 0
    for im in resized:
        out.paste(im, (x, 0))
        x += im.width
    return out

# =========================================================
# Palette visualization
# =========================================================
def save_palette_figure(save_path, box=28, pad=16, font_size=14):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    n = len(SUNRGBD_37_PALETTE)
    cols = 4
    rows = int(np.ceil(n / cols))

    cell_w = 260
    cell_h = box + 10

    W = pad * 2 + cols * cell_w
    H = pad * 2 + rows * cell_h + 20

    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((pad, 4), "SUNRGBD 37-class Palette", fill=(0, 0, 0), font=font)

    for i, (rgb, name) in enumerate(zip(SUNRGBD_37_PALETTE, SUNRGBD_CLASS_NAMES)):
        r = i // cols
        c = i % cols
        x = pad + c * cell_w
        y = pad + 20 + r * cell_h

        draw.rectangle([x, y, x + box, y + box], fill=tuple(rgb), outline=(0, 0, 0))
        draw.text((x + box + 10, y), f"{i}: {name}", fill=(0, 0, 0), font=font)

    img.save(save_path, quality=95)

# =========================================================
# Main
# =========================================================
def main():
    # ---- save palette figure ----
    palette_path = os.path.join(OUT_DIR, "SUNRGBD_palette.jpg")
    save_palette_figure(palette_path)

    # ---- sample visualization ----
    label_files = sorted(f for f in os.listdir(LABEL_DIR) if is_image(f))
    random.seed(SEED)
    random.shuffle(label_files)
    picked = label_files[:NUM_SAMPLES]

    saved = 0
    for fname in tqdm(picked, desc="Saving SUNRGBD show_20"):
        stem, _ = os.path.splitext(fname)
        rgb_path   = os.path.join(RGB_DIR, stem + ".jpg")
        depth_path = os.path.join(DEPTH_DIR, stem + ".png")
        label_path = os.path.join(LABEL_DIR, fname)

        if not (os.path.isfile(rgb_path) and os.path.isfile(depth_path)):
            continue

        rgb   = open_rgb(rgb_path)
        depth = open_depth_vis(depth_path)
        label = colorize_label(np.array(Image.open(label_path)))

        merged = hconcat_resize([rgb, depth, label])
        merged.save(os.path.join(OUT_DIR, stem + ".jpg"), quality=JPG_QUALITY)
        saved += 1

    print(f"Done ✔ Saved {saved}/{NUM_SAMPLES} samples")
    print(f"Palette saved to: {palette_path}")

if __name__ == "__main__":
    main()
