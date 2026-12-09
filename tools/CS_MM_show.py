import os
from pathlib import Path

from PIL import Image
import numpy as np

# ==========================
# 基本配置（Cityscapes 多模态）
# ==========================
DATA_ROOT = Path("/data/zd/data/cityscape/cityscapes/Cityscapes")  # Cityscapes 根目录
SPLIT = "train"  # "train" or "val"

RGB_ROOT = DATA_ROOT / "leftImg8bit" / SPLIT
DEPTH_ROOT = DATA_ROOT / "depthG" / SPLIT
EVENT_ROOT = DATA_ROOT / "event" / SPLIT
INFRA_ROOT = DATA_ROOT / "infrared" / SPLIT
MASK_ROOT = DATA_ROOT / "gtFine_7" / SPLIT

OUTPUT_DIR = DATA_ROOT / f"vis_20_samples_{SPLIT}"  # 可视化输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_VIS = 20        # 可视化的有效样本数量
GAP = 20          # 各模态之间的留白像素
MASK_NUM_CLASSES = 256  # 调色板长度按 256 类准备（0-255）


# ==========================
# 工具函数
# ==========================
def build_palette(num_classes: int = 256):
    """
    使用 Cityscapes 官方配色为前 7 个类别上色，其余类别设为 0。
    这里假定 7 类 trainId 分别为：
      0: road
      1: sidewalk
      2: building
      3: vegetation
      4: sky
      5: person
      6: car
    """
    # Cityscapes 官方颜色 (trainId 对应)
    # road, sidewalk, building, vegetation, sky, person, car
    cs7_colors = [
        (128, 64, 128),   # 0 road
        (244, 35, 232),   # 1 sidewalk
        (70, 70, 70),     # 2 building
        (107, 142, 35),   # 3 vegetation
        (70, 130, 180),   # 4 sky
        (220, 20, 60),    # 5 person
        (0, 0, 142),      # 6 car
    ]

    palette = []
    # 先填前 7 个类别的颜色
    for (r, g, b) in cs7_colors:
        palette.extend([r, g, b])

    # 剩下的类别全部用 0 占位
    remaining = 256 - len(cs7_colors)
    if remaining > 0:
        palette.extend([0, 0, 0] * remaining)

    # PIL 要求长度为 768
    if len(palette) < 256 * 3:
        palette.extend([0] * (256 * 3 - len(palette)))
    else:
        palette = palette[:256 * 3]

    return palette


PALETTE = build_palette(MASK_NUM_CLASSES)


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


# ==========================
# 主逻辑（Cityscapes 多模态）
# ==========================
def main():
    # 1. 遍历 RGB，按 Cityscapes 规则构造 base_id，并检查其他模态和 mask 是否存在
    valid_samples = []  # 每个元素: dict {base_id, city, rgb/dep/ev/infra/mask paths}
    total_rgb = 0

    cities = sorted([d for d in RGB_ROOT.iterdir() if d.is_dir()])
    print(f"[CS_MM] Found {len(cities)} cities under {RGB_ROOT}")

    for city_dir in cities:
        city = city_dir.name
        for rgb_path in city_dir.glob("*_leftImg8bit.png"):
            total_rgb += 1
            rgb_name = rgb_path.name
            if not rgb_name.endswith("_leftImg8bit.png"):
                continue

            # e.g. aachen_000167_000019_leftImg8bit.png -> aachen_000167_000019
            base_id = rgb_name[:-len("_leftImg8bit.png")]

            depth_path = DEPTH_ROOT / city / f"{base_id}_leftImg8bit.jpg"
            event_path = EVENT_ROOT / city / f"{base_id}_leftImg8bit.jpg"
            infra_path = INFRA_ROOT / city / f"{base_id}_leftImg8bit.jpg"
            mask_path = MASK_ROOT / city / f"{base_id}_gtFine_labelTrainIds.png"

            if not (depth_path.exists() and event_path.exists()
                    and infra_path.exists() and mask_path.exists()):
                continue

            valid_samples.append(
                dict(
                    base_id=base_id,
                    city=city,
                    rgb=rgb_path,
                    depth=depth_path,
                    event=event_path,
                    infra=infra_path,
                    mask=mask_path,
                )
            )

            if len(valid_samples) >= N_VIS:
                break
        if len(valid_samples) >= N_VIS:
            break

    print(
        f"[CS_MM] Split={SPLIT}: total RGB={total_rgb}, "
        f"collected valid samples for visualization = {len(valid_samples)}"
    )

    if len(valid_samples) == 0:
        print("No valid multi-modal samples found, skip visualization.")
        return

    # 2. 对每个样本做可视化
    for idx, sample in enumerate(valid_samples):
        rgb_path = sample["rgb"]
        depth_path = sample["depth"]
        event_path = sample["event"]
        infra_path = sample["infra"]
        mask_path = sample["mask"]
        sid = sample["base_id"]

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
        save_path = OUTPUT_DIR / f"{idx:02d}_{sid}_multimodal.jpg"
        concat_img.save(save_path, format="JPEG", quality=25, optimize=True)
        print(f"[{idx+1}/{len(valid_samples)}] Saved: {save_path}")

    print("Done.")


if __name__ == "__main__":
    main()
