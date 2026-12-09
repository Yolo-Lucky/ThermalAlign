# NYUDepthv2_show.py
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# =========================================================
# Paths
# =========================================================
ROOT = "/data/zd/dwp/dataset/NYUDepthv2"

RGB_DIR        = os.path.join(ROOT, "RGB")
DEPTH_DIR      = os.path.join(ROOT, "Depth")
LABEL_TID_DIR  = os.path.join(ROOT, "Label_trainid")  # 用这个上色
OUT_DIR        = os.path.join(ROOT, "data_show_20")
os.makedirs(OUT_DIR, exist_ok=True)

NUM_SAMPLES = 20
SEED = 123
JPG_QUALITY = 20

IGNORE = 255  # 若你的 trainid 用 255 表示 ignore，可保留；否则无影响

# =========================================================
# NYU40 palette
# =========================================================
NYU40_COLORS = [
    (174, 199, 232),  # 0 wall
    (152, 223, 138),  # 1 floor
    (31, 119, 180),   # 2 cabinet
    (255, 187, 120),  # 3 bed
    (188, 189, 34),   # 4 chair
    (140, 86, 75),    # 5 sofa
    (255, 152, 150),  # 6 table
    (214, 39, 40),    # 7 door
    (197, 176, 213),  # 8 window
    (148, 103, 189),  # 9 bookshelf
    (196, 156, 148),  # 10 picture
    (23, 190, 207),   # 11 counter
    (178, 76, 76),    # 12 blinds
    (247, 182, 210),  # 13 desk
    (66, 188, 102),   # 14 shelves
    (219, 219, 141),  # 15 curtain
    (140, 57, 197),   # 16 dresser
    (202, 185, 52),   # 17 pillow
    (51, 176, 203),   # 18 mirror
    (200, 54, 131),   # 19 floormat
    (92, 193, 61),    # 20 clothes
    (78, 71, 183),    # 21 ceiling
    (172, 114, 82),   # 22 books
    (255, 127, 14),   # 23 refrigerator
    (91, 163, 138),   # 24 television
    (153, 98, 156),   # 25 paper
    (140, 153, 101),  # 26 towel
    (158, 218, 229),  # 27 showercurtain
    (100, 125, 154),  # 28 box
    (178, 127, 135),  # 29 whiteboard
    (120, 185, 128),  # 30 person
    (146, 111, 194),  # 31 nightstand
    (44, 160, 44),    # 32 toilet
    (112, 128, 144),  # 33 sink
    (96, 207, 209),   # 34 lamp
    (227, 119, 194),  # 35 bathtub
    (213, 92, 176),   # 36 bag
    (94, 106, 211),   # 37 otherstructure
    (82, 84, 163),    # 38 otherfurniture
    (100, 85, 144),   # 39 otherprop
]

NYU40_NAMES = [
    "wall","floor","cabinet","bed","chair","sofa","table","door","window","bookshelf",
    "picture","counter","blinds","desk","shelves","curtain","dresser","pillow","mirror","floormat",
    "clothes","ceiling","books","refrigerator","television","paper","towel","showercurtain","box","whiteboard",
    "person","nightstand","toilet","sink","lamp","bathtub","bag","otherstructure","otherfurniture","otherprop"
]

# =========================================================
# Utils
# =========================================================
def is_image(fn: str):
    return fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

def open_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def open_depth_vis(path: str, p_low=1.0, p_high=99.0, eps=1e-6) -> Image.Image:
    """
    Depth 可视化：percentile 拉伸到 8-bit，再扩到 3ch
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
        out = np.clip(out, 0.0, 1.0) * 255.0

    out = out.astype(np.uint8)
    depth3 = np.stack([out, out, out], axis=-1)
    return Image.fromarray(depth3, mode="RGB")

def colorize_trainid(trainid: np.ndarray) -> Image.Image:
    """
    trainid: H,W uint8
      - 支持 {0..39} (NYU40)
      - 若存在 255(ignore)，会渲染为黑色
    """
    if trainid.ndim != 2:
        trainid = trainid[..., 0]

    h, w = trainid.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)

    for cid, rgb in enumerate(NYU40_COLORS):
        color[trainid == cid] = rgb

    color[trainid == IGNORE] = (0, 0, 0)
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
def save_palette_figure(save_path, box=28, pad=16, font_size=14, cols=4):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    n = len(NYU40_COLORS)
    rows = int(np.ceil(n / cols))

    cell_w = 280
    cell_h = box + 12

    W = pad * 2 + cols * cell_w
    H = pad * 2 + rows * cell_h + 22

    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 4), "NYUDepthv2 NYU40 Palette", fill=(0, 0, 0), font=font)

    for i, (rgb, name) in enumerate(zip(NYU40_COLORS, NYU40_NAMES)):
        r = i // cols
        c = i % cols
        x = pad + c * cell_w
        y = pad + 22 + r * cell_h

        draw.rectangle([x, y, x + box, y + box], fill=rgb, outline=(0, 0, 0))
        draw.text((x + box + 10, y), f"{i}: {name}", fill=(0, 0, 0), font=font)

    img.save(save_path, quality=95)

# =========================================================
# Main
# =========================================================
def main():
    if not (os.path.isdir(RGB_DIR) and os.path.isdir(DEPTH_DIR) and os.path.isdir(LABEL_TID_DIR)):
        raise FileNotFoundError("RGB / Depth / Label_trainid folder missing under NYUDepthv2 root.")

    # 1) 单独保存 palette 图
    palette_path = os.path.join(OUT_DIR, "NYU40_palette.jpg")
    save_palette_figure(palette_path)

    # 2) 随机抽 20 张可视化
    label_files = sorted(f for f in os.listdir(LABEL_TID_DIR) if is_image(f))
    if len(label_files) == 0:
        raise RuntimeError("No Label_trainid files found.")

    random.seed(SEED)
    random.shuffle(label_files)
    picked = label_files[:NUM_SAMPLES]

    saved = 0
    for fname in tqdm(picked, desc="Saving NYUDepthv2 show_20"):
        stem, _ = os.path.splitext(fname)

        # 常见：RGB 是 jpg / png；Depth 是 png；trainid 是 png
        rgb_path = None
        for ext in [".jpg", ".png", ".jpeg", ".bmp"]:
            p = os.path.join(RGB_DIR, stem + ext)
            if os.path.isfile(p):
                rgb_path = p
                break
        depth_path = None
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            p = os.path.join(DEPTH_DIR, stem + ext)
            if os.path.isfile(p):
                depth_path = p
                break
        label_path = os.path.join(LABEL_TID_DIR, fname)

        if rgb_path is None or depth_path is None or (not os.path.isfile(label_path)):
            continue

        rgb = open_rgb(rgb_path)
        depth = open_depth_vis(depth_path)
        lab_tid = np.array(Image.open(label_path))
        lab_color = colorize_trainid(lab_tid)

        merged = hconcat_resize([rgb, depth, lab_color])
        merged.save(os.path.join(OUT_DIR, stem + ".jpg"), quality=JPG_QUALITY)
        saved += 1

    print(f"Done ✔ Saved {saved}/{NUM_SAMPLES} samples to: {OUT_DIR}")
    print(f"Palette saved to: {palette_path}")

if __name__ == "__main__":
    main()
