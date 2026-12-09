import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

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
    img = (img - vmin) / denom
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

def batch_convert(modality_dir: str, mode: str):
    """
    modality_dir: 例如 /data/.../DELIVER_clean/depth/
    mode: 'depth' 或 'event'
    """
    img_dir = Path(modality_dir) / mode
    save_dir = Path(modality_dir) / "{}_color".format(mode)
    save_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(img_dir.glob("*.png"))
    print(f"🔍 Found {len(all_imgs)} {mode} images in {img_dir}")

    for img_path in tqdm(all_imgs, desc=f"Processing {mode}"):
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue

        if mode == "Depth":
            colored = colorize_depth(img)
        else:
            colored = colorize_event(img, thr=5)

        cv2.imwrite(str(save_dir / img_path.name), colored)

    print(f"✅ Done! Saved colored {mode} images to: {save_dir}")

if __name__ == "__main__":
    depth_dir = "/data/zd/dwp/dataset/NYUDepthv2"
    batch_convert(depth_dir, mode="Depth")


    depth_dir = "/data/zd/dwp/dataset/SUNRGBD"
    batch_convert(depth_dir, mode="Depth")
