import os
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

# --------------------
# 路径设置
# --------------------
SRC = Path("/data/zd/dwp/dataset/NYUDepthv2/Label/")
DST = Path("/data/zd/dwp/dataset/NYUDepthv2/Label_trainid/")


DST.mkdir(parents=True, exist_ok=True)


def process_label(arr):
    """
    arr: numpy array of shape (H, W), dtype uint8
    操作：
      - 所有正常标签都执行 (label - 1) % 256
      - 这意味着:
            0 → 255 (ignore)
            1 → 0
            2 → 1
            ...
            38 → 37
      - 原本 255 ignore → 254，但我们要保留成 255，因此需单独恢复。
    """
    out = arr.copy().astype(np.uint8)

    ignore_mask = (out == 255)  # 原始 ignore

    # 关键一句：uint8 会自动 wrap-around
    out = (out - 1).astype(np.uint8)

    # 恢复原始 ignore=255
    out[ignore_mask] = 255

    return out


def main():
    files = sorted([f for f in SRC.iterdir() if f.suffix.lower() in [".png", ".jpg", ".jpeg"]])

    print(f"Found {len(files)} label files.")

    for fpath in tqdm(files, desc="Processing labels"):
        arr = np.array(Image.open(fpath)).astype(np.uint8)

        new_arr = process_label(arr)

        save_path = DST / fpath.name
        Image.fromarray(new_arr, mode="L").save(save_path)

    print("Done! Processed labels saved to:", DST)


if __name__ == "__main__":
    main()
