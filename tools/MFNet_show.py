# # extract_official_palette.py
# import os
# import numpy as np
# from PIL import Image
# from collections import defaultdict
# from tqdm import tqdm
# from collections import defaultdict, Counter
#
# ROOT = "/data/zd/dwp/dataset/MFNet"
# LABEL_DIR = os.path.join(ROOT, "labels")   # .png (单通道 id)
# VIS_DIR   = os.path.join(ROOT, "visual")   # .jpg (可视化图)
#
# IGNORE_ID = 0          # 原始标签里 0 是 unlabeled（你也可以提取它的颜色）
# TOPK = 5               # 每个类打印前 TOPK 个候选颜色
#
# def rgb_to_int(rgb_arr):
#     """(H,W,3) uint8 -> (H,W) int32 key"""
#     return (rgb_arr[..., 0].astype(np.int32) << 16) | (rgb_arr[..., 1].astype(np.int32) << 8) | rgb_arr[..., 2].astype(np.int32)
#
# def int_to_rgb(v):
#     return (int((v >> 16) & 255), int((v >> 8) & 255), int(v & 255))
#
# # 收集每个 class 的颜色计数（跨所有图累计）
# color_counter = defaultdict(Counter)
#
# jpg_files = sorted([f for f in os.listdir(VIS_DIR) if f.lower().endswith(".jpg")])
#
# paired = 0
# for jf in tqdm(jpg_files, desc="Extracting palette from JPG visual"):
#     stem = os.path.splitext(jf)[0]
#     label_path = os.path.join(LABEL_DIR, stem + ".png")
#     vis_path   = os.path.join(VIS_DIR, jf)
#
#     if not os.path.isfile(label_path):
#         continue
#
#     paired += 1
#     lab = np.array(Image.open(label_path))
#     vis = np.array(Image.open(vis_path).convert("RGB"))
#
#     # 防止尺寸不一致（有些可视化可能 resize 过）
#     if vis.shape[0] != lab.shape[0] or vis.shape[1] != lab.shape[1]:
#         vis = np.array(Image.fromarray(vis).resize((lab.shape[1], lab.shape[0]), resample=Image.BILINEAR))
#
#     vis_key = rgb_to_int(vis)  # H,W int
#
#     for cls_id in np.unique(lab):
#         if cls_id == IGNORE_ID:
#             continue
#         m = (lab == cls_id)
#         if not np.any(m):
#             continue
#         keys = vis_key[m].reshape(-1)
#         # 统计该类在本图内出现的颜色
#         color_counter[int(cls_id)].update(keys.tolist())
#
# print(f"\nPaired visual/label files: {paired}")
#
# print("\n=== Extracted palette (label_id -> top colors from JPG visual) ===")
# for cls_id in sorted(color_counter.keys()):
#     total = sum(color_counter[cls_id].values())
#     top = color_counter[cls_id].most_common(TOPK)
#
#     # 主色（多数投票）
#     main_rgb = int_to_rgb(top[0][0]) if top else None
#
#     print(f"\nClass {cls_id}: main={main_rgb}, total_pixels={total}")
#     for k, cnt in top:
#         rgb = int_to_rgb(k)
#         ratio = cnt / total if total > 0 else 0.0
#         print(f"  {rgb}  count={cnt}  ratio={ratio:.4f}")
#
#
#
#


import os
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = "/data/zd/dwp/dataset/MFNet"

# 输入
SPLIT_TXT   = os.path.join(ROOT, "train.txt")  # 也可换 val.txt / test_day.txt ...
RGB_DIR     = os.path.join(ROOT, "images")
COLOR_DIR   = os.path.join(ROOT, "label_color")  # 你上一段代码生成的彩色标签目录

# 输出
OUT_DIR     = os.path.join(ROOT, "data_show_20")
os.makedirs(OUT_DIR, exist_ok=True)

# 保存参数
NUM_SAVE = 20
JPEG_QUALITY = 20   # 你说的“质量20”

# 可能的 NIR 目录候选（如果不是 4 通道图）
NIR_DIR_CANDIDATES = [
    os.path.join(ROOT, "nir"),
    os.path.join(ROOT, "NIR"),
    os.path.join(ROOT, "infrared"),
    os.path.join(ROOT, "IR"),
    os.path.join(ROOT, "ir"),
    os.path.join(ROOT, "images_nir"),
    os.path.join(ROOT, "images_ir"),
]

def read_rgb_and_nir(name_no_ext: str):
    """
    返回:
      rgb: PIL.Image RGB
      nir: PIL.Image L (单通道灰度，0~255)
    """
    rgb_path = os.path.join(RGB_DIR, f"{name_no_ext}.png")
    img = Image.open(rgb_path)

    # 情况 A：RGBA / 4通道(例如 RGB+NIR)
    if img.mode in ("RGBA", "LA"):
        arr = np.array(img)
        if arr.ndim == 3 and arr.shape[2] >= 4:
            rgb = Image.fromarray(arr[:, :, :3]).convert("RGB")
            nir = Image.fromarray(arr[:, :, 3]).convert("L")
            return rgb, nir

    # 情况 A-2：有些 PNG 会是 “RGB” 但实际带 alpha 通道读不出来，强制转 RGBA 再试一次
    img_rgba = img.convert("RGBA")
    arr = np.array(img_rgba)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = Image.fromarray(arr[:, :, :3]).convert("RGB")
        nir = Image.fromarray(arr[:, :, 3]).convert("L")
        return rgb, nir

    # 情况 B：RGB 和 NIR 分开存 —— 尝试在候选目录/候选文件名中找 NIR
    rgb = img.convert("RGB")

    # 1) 先在候选 NIR 目录里找同名 png
    for nir_dir in NIR_DIR_CANDIDATES:
        nir_path = os.path.join(nir_dir, f"{name_no_ext}.png")
        if os.path.isfile(nir_path):
            nir = Image.open(nir_path).convert("L")
            return rgb, nir

    # 2) 再尝试一些常见后缀文件名
    suffixes = ["_nir", "_NIR", "_ir", "_IR", "_infrared", "_Infrared"]
    for suf in suffixes:
        nir_path = os.path.join(RGB_DIR, f"{name_no_ext}{suf}.png")
        if os.path.isfile(nir_path):
            nir = Image.open(nir_path).convert("L")
            return rgb, nir

    # 实在找不到：用全黑占位（不让脚本崩）
    nir = Image.fromarray(np.zeros((rgb.height, rgb.width), dtype=np.uint8), mode="L")
    return rgb, nir


def to_3ch_gray(nir_L: Image.Image) -> Image.Image:
    """把单通道 nir 转成 3 通道灰度，便于拼接显示。"""
    return Image.merge("RGB", (nir_L, nir_L, nir_L))


def hstack_images(img_list):
    """横向拼接 PIL 图像（要求高度一致；不一致则以第一张为准 resize）。"""
    base_h = img_list[0].height
    aligned = []
    for im in img_list:
        if im.height != base_h:
            new_w = int(round(im.width * (base_h / im.height)))
            im = im.resize((new_w, base_h), resample=Image.BILINEAR)
        aligned.append(im)

    total_w = sum(im.width for im in aligned)
    out = Image.new("RGB", (total_w, base_h))
    x = 0
    for im in aligned:
        out.paste(im, (x, 0))
        x += im.width
    return out


def main():
    # 读 split 列表
    with open(SPLIT_TXT, "r") as f:
        names = [line.strip() for line in f if line.strip()]

    # 取前 20 张（你也可以改成随机：random.sample）
    sel = names[:NUM_SAVE]

    for name in tqdm(sel, desc="Saving show images"):
        rgb, nir = read_rgb_and_nir(name)

        color_path = os.path.join(COLOR_DIR, f"{name}.png")
        if not os.path.isfile(color_path):
            # 如果你的 label_color 是 jpg 或者其它后缀，按需改这里
            raise FileNotFoundError(f"Missing color label: {color_path}")
        color = Image.open(color_path).convert("RGB")

        # 统一宽高（以 rgb 为基准）
        nir_rgb = to_3ch_gray(nir).resize(rgb.size, resample=Image.BILINEAR)
        color   = color.resize(rgb.size, resample=Image.NEAREST)  # label 图用 NEAREST 更安全

        panel = hstack_images([rgb, nir_rgb, color])

        out_path = os.path.join(OUT_DIR, f"{name}.jpg")
        panel.save(out_path, format="JPEG", quality=JPEG_QUALITY)

    print(f"Done ✔ Saved {len(sel)} panels to: {OUT_DIR}")


if __name__ == "__main__":
    main()
