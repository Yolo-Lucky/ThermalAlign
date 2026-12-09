import numpy as np
from PIL import Image


def check_image_channels(img_path):
    """查看一张图片是几通道，并输出形状"""
    img = Image.open(img_path)
    img_np = np.array(img)

    print(f"✅ 图片路径: {img_path}")
    print(f"✅ 图片形状 (H, W, C): {img_np.shape}")
    print(f"✅ 通道数: {img_np.shape[-1] if img_np.ndim == 3 else 1}")

    if img_np.ndim == 2:
        print("✅ 这是 单通道 灰度图 / 标签图 (1 channel)")
    elif img_np.ndim == 3:
        if img_np.shape[-1] == 3:
            print("✅ 这是 RGB 三通道图")
        elif img_np.shape[-1] == 4:
            print("✅ 这是 RGBA 四通道图")
        else:
            print(f"✅ 这是 {img_np.shape[-1]} 通道图")


# --------------- 使用方法 ---------------
# 把你的图片路径填进去
check_image_channels("/data1/dwp/data/MSRS/train/label_trainid/00001D.png")