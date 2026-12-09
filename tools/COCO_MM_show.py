import os
from pathlib import Path

from PIL import Image
import numpy as np

# ==========================
# 基本配置
# ==========================
DATA_ROOT = Path("/data1/zd/coco")  # TODO: 改成你的数据集根目录
DEPTH_DIR = DATA_ROOT / "depth"
EVENT_DIR = DATA_ROOT / "event"
INFRA_DIR = DATA_ROOT / "infrared"
MASK_DIR = DATA_ROOT / "masks"
RGB_DIR = DATA_ROOT / "rgb"

OUTPUT_DIR = DATA_ROOT / "vis_20_samples"  # 可视化输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_VIS = 20        # 可视化的有效样本数量
GAP = 20          # 各模态之间的留白像素
MASK_NUM_CLASSES = 256  # 调色板长度按 256 类准备（0-255）


# ==========================
# 工具函数
# ==========================
def build_palette(num_classes: int = 256):
    """
    生成一个简单的调色板（伪 coco-stuff 风格）：
    每个类别一个颜色，保证不同类别颜色不同。
    如果你有真实的 COCO-Stuff 调色板，可以在这里直接写死：
      palette = [r0,g0,b0, r1,g1,b1, ..., r255,g255,b255]
    """
    palette = []
    for i in range(num_classes):
        # 简单的颜色映射，保证变化即可
        r = (i * 37) % 256
        g = (i * 17) % 256
        b = (i * 29) % 256
        palette.extend([r, g, b])

    # PIL 要求调色板长度为 768（256*3）
    if len(palette) < 256 * 3:
        palette.extend([0] * (256 * 3 - len(palette)))
    else:
        palette = palette[:256 * 3]

    return palette


PALETTE = build_palette(MASK_NUM_CLASSES)


def collect_ids(folder: Path, exts):
    """从文件夹中收集指定后缀的文件名（去掉后缀），返回一个 ID 集合。"""
    ids = set()
    if not folder.exists():
        print(f"[Warning] Folder not found: {folder}")
        return ids

    for name in os.listdir(folder):
        p = folder / name
        if not p.is_file():
            continue
        if p.suffix.lower() in exts:
            ids.add(p.stem)
    return ids


def find_file_by_stem(folder: Path, stem: str, allowed_exts):
    """在 folder 中根据 stem 找一个实际存在的文件，后缀在 allowed_exts 中。"""
    for ext in allowed_exts:
        cand = folder / f"{stem}{ext}"
        if cand.exists():
            return cand
    # 宽松搜索，防止有其他后缀
    for f in folder.glob(stem + ".*"):
        if f.suffix.lower() in allowed_exts:
            return f
    return None


def colorize_mask(mask_img: Image.Image) -> Image.Image:
    """
    将单通道 mask 上色：
    - 输入：PIL Image（mode=L 或 P），像素值为类别 ID
    - 输出：RGB 彩色可视化
    """
    mask_np = np.array(mask_img).astype(np.uint8)
    pal_img = Image.fromarray(mask_np, mode="P")
    pal_img.putpalette(PALETTE)
    return pal_img.convert("RGB")


def ensure_rgb_and_resize(img: Image.Image, size):
    """将图像转为 RGB 并 resize 到给定 size。"""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != size:
        img = img.resize(size, resample=Image.BILINEAR)
    return img


def ensure_mask_and_resize(mask: Image.Image, size):
    """将 mask resize 到给定 size（最近邻），保持标签不出错。"""
    if mask.size != size:
        mask = mask.resize(size, resample=Image.NEAREST)
    return mask


def concat_with_gaps(images, gap=20, bg_color=(255, 255, 255)):
    """
    将若干 RGB 图像横向拼接，中间留 gap 像素的白色间隔。
    images: list of PIL.Image (mode=RGB)
    """
    widths = [im.size[0] for im in images]
    heights = [im.size[1] for im in images]

    total_width = sum(widths) + gap * (len(images) - 1)
    max_height = max(heights)

    canvas = Image.new("RGB", (total_width, max_height), bg_color)
    x = 0
    for i, im in enumerate(images):
        canvas.paste(im, (x, 0))
        x += im.size[0] + gap

    return canvas


def compute_global_mask_ids(mask_dir: Path):
    """
    扫描整个 masks 目录，统计所有 mask 中出现过的像素 ID（去重）。
    返回一个排序后的 list。
    """
    all_ids = set()
    if not mask_dir.exists():
        print(f"[Warning] Mask folder not found: {mask_dir}")
        return []

    mask_files = [f for f in os.listdir(mask_dir) if f.lower().endswith(".png")]
    print(f"Scanning {len(mask_files)} mask files for global unique IDs...")

    for i, name in enumerate(mask_files):
        p = mask_dir / name
        try:
            mask = Image.open(p)
            mask_np = np.array(mask)
            unique_ids = np.unique(mask_np)
            all_ids.update(unique_ids.tolist())
        except Exception as e:
            print(f"[Warning] Failed to read mask {p}: {e}")
            continue

    global_ids = sorted(list(all_ids))
    return global_ids


# ==========================
# 主逻辑
# ==========================
def main():
    # 1. 收集每个模态的 ID（按照文件名 stem）
    depth_ids = collect_ids(DEPTH_DIR, exts={".jpg", ".jpeg"})
    event_ids = collect_ids(EVENT_DIR, exts={".jpg", ".jpeg"})
    infra_ids = collect_ids(INFRA_DIR, exts={".jpg", ".jpeg"})
    rgb_ids = collect_ids(RGB_DIR, exts={".jpg", ".jpeg"})
    mask_ids = collect_ids(MASK_DIR, exts={".png"})

    # 2. 求交集：多模态齐全的 ID
    valid_ids = sorted(depth_ids & event_ids & infra_ids & rgb_ids & mask_ids)
    print(f"Found {len(valid_ids)} valid multi-modal samples "
          f"(depth+event+infrared+rgb+masks all exist).")

    # 3. 统计整个数据集 masks 中出现过的所有标签 ID
    global_mask_ids = compute_global_mask_ids(MASK_DIR)
    print("\n========== Global Unique Mask IDs (over ALL masks) ==========")
    print(f"Count: {len(global_mask_ids)}")
    print("IDs:", global_mask_ids)
    print("=============================================================\n")

    if len(valid_ids) == 0:
        print("No valid multi-modal IDs found, skip visualization.")
        return

    # 4. 选择前 N_VIS 个进行可视化（如果数量少于 N_VIS，则全部可视化）
    selected_ids = valid_ids[:N_VIS]
    print(f"Will visualize {len(selected_ids)} samples.")

    for idx, sid in enumerate(selected_ids):
        # 找到各模态对应的文件
        depth_path = find_file_by_stem(DEPTH_DIR, sid, {".jpg", ".jpeg"})
        event_path = find_file_by_stem(EVENT_DIR, sid, {".jpg", ".jpeg"})
        infra_path = find_file_by_stem(INFRA_DIR, sid, {".jpg", ".jpeg"})
        rgb_path = find_file_by_stem(RGB_DIR, sid, {".jpg", ".jpeg"})
        mask_path = find_file_by_stem(MASK_DIR, sid, {".png"})

        if None in [depth_path, event_path, infra_path, rgb_path, mask_path]:
            print(f"[Warning] Skipping {sid} because some modality file is missing "
                  f"even though ID set matched.")
            continue

        # 读取图片
        rgb_img = Image.open(rgb_path)
        depth_img = Image.open(depth_path)
        infra_img = Image.open(infra_path)
        event_img = Image.open(event_path)
        mask_img = Image.open(mask_path)

        # 统一尺寸（以 RGB 尺寸为准）
        base_size = rgb_img.size  # (W, H)
        rgb_vis = ensure_rgb_and_resize(rgb_img, base_size)
        depth_vis = ensure_rgb_and_resize(depth_img, base_size)
        infra_vis = ensure_rgb_and_resize(infra_img, base_size)
        event_vis = ensure_rgb_and_resize(event_img, base_size)

        mask_img = ensure_mask_and_resize(mask_img, base_size)
        mask_vis = colorize_mask(mask_img)

        # 拼接：rgb → depth → infrared → event → masks
        concat_img = concat_with_gaps(
            [rgb_vis, depth_vis, infra_vis, event_vis, mask_vis],
            gap=GAP,
            bg_color=(255, 255, 255),
        )

        # 保存到输出目录
        save_path = OUTPUT_DIR / f"{idx:02d}_{sid}_multimodal.png"
        concat_img.save(save_path)
        print(f"[{idx+1}/{len(selected_ids)}] Saved: {save_path}")

    print("Done.")


if __name__ == "__main__":
    main()
