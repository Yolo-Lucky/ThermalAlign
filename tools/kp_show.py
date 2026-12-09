import os
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = "/data/zd/dwp/dataset/KPdataset_concise"

RGB_DIR   = os.path.join(ROOT, "images_rename")
NIR_DIR   = os.path.join(ROOT, "nir")
LABC_DIR  = os.path.join(ROOT, "labels_color")

OUT_DIR   = os.path.join(ROOT, "data_show_20")
os.makedirs(OUT_DIR, exist_ok=True)

# 选多少张
NUM_SAMPLES = 20

# 保存质量（仅对 JPG 有效）
JPG_QUALITY = 20

# 是否随机抽样（False 则取排序后前 NUM_SAMPLES）
RANDOM_SAMPLE = True

# 固定随机种子，保证可复现
SEED = 123


def load_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_nir(path: str) -> Image.Image:
    # 你生成的是 3ch png，这里也强制成 RGB
    return Image.open(path).convert("RGB")


def load_label_color(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def hconcat_resize(im_list):
    """
    横向拼接：把所有图 resize 到同一高度（取最小高度），保持宽高比
    """
    heights = [im.height for im in im_list]
    target_h = min(heights)

    resized = []
    for im in im_list:
        if im.height != target_h:
            new_w = int(round(im.width * (target_h / im.height)))
            im = im.resize((new_w, target_h), resample=Image.BILINEAR)
        resized.append(im)

    total_w = sum(im.width for im in resized)
    out = Image.new("RGB", (total_w, target_h))
    x = 0
    for im in resized:
        out.paste(im, (x, 0))
        x += im.width
    return out


def main():
    # 用 labels_color 作为基准，因为它一定有 label
    label_files = sorted([f for f in os.listdir(LABC_DIR) if f.lower().endswith(".png")])
    if len(label_files) == 0:
        raise RuntimeError(f"No label_color png found in: {LABC_DIR}")

    stems = [os.path.splitext(f)[0] for f in label_files]

    if RANDOM_SAMPLE:
        random.seed(SEED)
        random.shuffle(stems)

    stems = stems[:NUM_SAMPLES]

    saved = 0
    for stem in tqdm(stems, desc="Saving KP show images"):
        rgb_path = os.path.join(RGB_DIR, stem + ".jpg")
        nir_path = os.path.join(NIR_DIR, stem + ".png")
        lab_path = os.path.join(LABC_DIR, stem + ".png")

        if not (os.path.isfile(rgb_path) and os.path.isfile(nir_path) and os.path.isfile(lab_path)):
            # 跳过缺失样本
            continue

        rgb = load_rgb(rgb_path)
        nir = load_nir(nir_path)
        lab = load_label_color(lab_path)

        merged = hconcat_resize([rgb, nir, lab])

        out_path = os.path.join(OUT_DIR, stem + ".jpg")
        merged.save(out_path, quality=JPG_QUALITY)
        saved += 1

    print(f"Done ✔ Saved {saved} images to: {OUT_DIR}")


if __name__ == "__main__":
    main()
