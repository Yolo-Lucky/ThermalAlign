#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
COCO-Stuff 171 trainId  -->  COCO 91-stuff trainId (continuous)

Input:
    0   ~ 79   : thing classes
    80  ~ 170  : stuff classes (91)
    255        : ignore

Output:
    0   ~ 90   : stuff classes
    255        : ignore
"""

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# ============================
# 手动配置路径（只改这里）
# ============================
IN_DIR  = "/data1/dwp/data/coco/coco/masks"
OUT_DIR = "/data1/dwp/data/coco/coco/masks_91stuff_trainId"
EXT = ".png"

# ============================
# 常量定义
# ============================
IGNORE_LABEL = 255
STUFF_START = 80
STUFF_END = 170  # inclusive


def convert_171_to_91stuff(mask: np.ndarray) -> np.ndarray:
    """
    Convert one COCO-Stuff 171 trainId mask to 91-stuff trainId mask.
    """
    out = np.full_like(mask, IGNORE_LABEL)

    stuff_region = (mask >= STUFF_START) & (mask <= STUFF_END)
    out[stuff_region] = mask[stuff_region] - STUFF_START

    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    files = sorted([f for f in os.listdir(IN_DIR) if f.endswith(EXT)])
    assert len(files) > 0, f"No {EXT} files found in {IN_DIR}"

    # -------------------------
    # sanity check
    # -------------------------
    sample_path = os.path.join(IN_DIR, files[0])
    sample = np.array(Image.open(sample_path))
    uniq = np.unique(sample)

    print("[Sanity Check]")
    print(f"  sample file   : {files[0]}")
    print(f"  min label     : {uniq.min()}")
    print(f"  max label     : {uniq.max()}")
    print(f"  unique labels : {len(uniq)}")
    print(f"  has stuff     : {np.any((uniq >= 80) & (uniq <= 170))}")
    print(f"  has thing     : {np.any((uniq >= 0) & (uniq < 80))}")
    print("-" * 50)

    # -------------------------
    # conversion
    # -------------------------
    for fname in tqdm(files, desc="Converting COCO-171 -> 91-stuff"):
        in_path = os.path.join(IN_DIR, fname)
        out_path = os.path.join(OUT_DIR, fname)

        mask = np.array(Image.open(in_path))
        out_mask = convert_171_to_91stuff(mask)

        Image.fromarray(out_mask.astype(np.uint8), mode="L").save(out_path)

    print(f"[Done] Saved converted masks to: {OUT_DIR}")


if __name__ == "__main__":
    main()
