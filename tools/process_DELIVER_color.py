import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 避免服务器无显示环境报错
import matplotlib.pyplot as plt
from tqdm import tqdm


# =========================
#  你给的两个着色函数
# =========================
def colorize_depth(image: np.ndarray) -> np.ndarray:
    """
    Depth 可视化：Spectral_r 伪彩（近暖远冷），输出 RGB uint8
    输入 image 可为 HxW 或 HxWx1/3，数值范围任意（会自适应归一化）
    """
    if image.ndim == 3:
        # 若有多个通道，取第一通道
        image = image[:, :, 0]
    img = image.astype(np.float32)
    vmin, vmax = float(img.min()), float(img.max())
    denom = (vmax - vmin) if vmax > vmin else 1.0
    img = 1 - (img - vmin) / denom
    img = (img * 255).clip(0, 255).astype(np.uint8)

    cmap = plt.get_cmap("Spectral_r")       # 返回的是 RGBA, 0..1
    rgb = (cmap(img)[..., :3] * 255).astype(np.uint8)  # 直接是 RGB
    return rgb


def colorize_event(image: np.ndarray, thr: int = 5) -> np.ndarray:
    """
    Event 可视化：白色背景；正事件=红，负事件=蓝，输出 RGB uint8
    - 若为 3 通道：默认用 BGR 顺序（cv2 读取），B 通道代表负极性，R 通道代表正极性
    - 若为 1 通道：把非零像素当“事件”，使用灰度强度映射为红（正）/蓝（负）无法区分极性，只用深灰/黑显示
    参数:
      thr: 抑制微弱噪点的阈值（0~255）
    """
    H, W = image.shape[:2]
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)  # 白背景

    if image.ndim == 3:
        # OpenCV 是 BGR 顺序
        B = image[..., 0].astype(np.int16)
        G = image[..., 1].astype(np.int16)
        R = image[..., 2].astype(np.int16)

        # 事件强度（取 R/B 的较大值，可做简单归一化）
        pos = np.clip(R - B, 0, 255).astype(np.uint8)   # 正极性强度
        neg = np.clip(B - R, 0, 255).astype(np.uint8)   # 负极性强度

        # 可选：阈值去噪
        pos_mask = pos > thr
        neg_mask = neg > thr

        # 把强度映射成覆盖在白底的颜色（强度越大越接近纯色）
        # 线性叠加：new = white*(1-a) + color*a  等价于 255 - a*(255-color)
        # 这里 a = 强度/255
        # 红色 [255,0,0]；蓝色 [0,0,255]
        # 对正事件（红）
        a_pos = (pos.astype(np.float32) / 255.0)[..., None]
        color_red = np.array([255, 0, 0], dtype=np.float32)
        canvas[pos_mask] = (255.0 - a_pos[pos_mask] * (255.0 - color_red)).astype(np.uint8)

        # 对负事件（蓝）
        a_neg = (neg.astype(np.float32) / 255.0)[..., None]
        color_blue = np.array([0, 0, 255], dtype=np.float32)
        canvas[neg_mask] = (255.0 - a_neg[neg_mask] * (255.0 - color_blue)).astype(np.uint8)

    else:
        # 单通道：仅把非零当事件，显示为深灰/黑（无极性信息）
        gray = image.astype(np.uint8)
        mask = gray > thr
        # 用灰度强度让像素从白→黑
        a = (gray.astype(np.float32) / 255.0)[..., None]
        canvas[mask] = (255.0 * (1.0 - a[mask])).astype(np.uint8)

    return canvas


# =========================
#  批量处理函数
# =========================

ROOT = Path("/data/yrz/data/DELIVER")  # 按需修改
WEATHERS = ["cloud", "fog", "night", "rain", "sun"]
SPLITS = ["train", "val", "test"]


def process_depth():
    src_root = ROOT / "depth"
    dst_root = ROOT / "depth_color"

    for weather in WEATHERS:
        for split in SPLITS:
            src_split_dir = src_root / weather / split
            if not src_split_dir.exists():
                continue

            # 统计所有 png 数量用于 tqdm
            png_files = []
            for map_dir in src_split_dir.iterdir():
                if not map_dir.is_dir():
                    continue
                png_files.extend(list(map_dir.glob("*.png")))
            if not png_files:
                continue

            print(f"[Depth] weather={weather}, split={split}, files={len(png_files)}")

            for src_path in tqdm(png_files):
                # 相对路径：depth/cloud/train/MAP_xxx/xxx.png
                rel = src_path.relative_to(src_root)  # cloud/train/...
                dst_path = dst_root / rel             # depth_color/cloud/train/...

                dst_path.parent.mkdir(parents=True, exist_ok=True)

                # 保持深度原始类型读取（可能是 16-bit）
                depth_img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
                if depth_img is None:
                    print(f"[WARN] failed to read depth: {src_path}")
                    continue

                rgb = colorize_depth(depth_img)  # RGB
                # 存成 BGR 以兼容常规 OpenCV 读取
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(dst_path), bgr)


def process_event():
    src_root = ROOT / "event"
    dst_root = ROOT / "event_color"

    for weather in WEATHERS:
        for split in SPLITS:
            src_split_dir = src_root / weather / split
            if not src_split_dir.exists():
                continue

            png_files = []
            for map_dir in src_split_dir.iterdir():
                if not map_dir.is_dir():
                    continue
                png_files.extend(list(map_dir.glob("*.png")))
            if not png_files:
                continue

            print(f"[Event] weather={weather}, split={split}, files={len(png_files)}")

            for src_path in tqdm(png_files):
                rel = src_path.relative_to(src_root)   # cloud/train/...
                dst_path = dst_root / rel              # event_color/cloud/train/...

                dst_path.parent.mkdir(parents=True, exist_ok=True)

                # Event 用常规 BGR 读取
                ev_img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
                if ev_img is None:
                    print(f"[WARN] failed to read event: {src_path}")
                    continue

                rgb = colorize_event(ev_img)  # RGB
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(dst_path), bgr)


if __name__ == "__main__":
    print("Start processing depth → depth_color ...")
    process_depth()
    print("Done depth.")

    # print("Start processing event → event_color ...")
    # process_event()
    # print("Done event.")
