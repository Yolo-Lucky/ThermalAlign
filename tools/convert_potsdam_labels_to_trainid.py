import argparse
import os
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

IGNORE = 255

POTSDAM_COLOR_TO_TRAINID: Dict[Tuple[int, int, int], int] = {
    (255, 255, 255): 0,  # impervious_surface
    (0, 0, 255): 1,      # building
    (0, 255, 255): 2,    # low_vegetation
    (0, 255, 0): 3,      # tree
    (255, 255, 0): 4,    # car
    (255, 0, 0): 5,      # clutter
}
POTSDAM_COLORS = np.array(list(POTSDAM_COLOR_TO_TRAINID.keys()), dtype=np.int16)
POTSDAM_TRAINIDS = np.array(list(POTSDAM_COLOR_TO_TRAINID.values()), dtype=np.uint8)


def convert_label_rgb_to_trainid(label_rgb: np.ndarray, nearest_tol: int = 24) -> np.ndarray:
    if label_rgb.ndim != 3 or label_rgb.shape[2] != 3:
        raise ValueError(f"label must be HxWx3 RGB, got {label_rgb.shape}")

    out = np.full(label_rgb.shape[:2], IGNORE, dtype=np.uint8)
    for color, tid in POTSDAM_COLOR_TO_TRAINID.items():
        mask = np.all(label_rgb == np.array(color, dtype=np.uint8), axis=-1)
        out[mask] = tid

    unknown_mask = out == IGNORE
    if np.any(unknown_mask):
        px = label_rgb[unknown_mask].astype(np.int16)
        dists = np.abs(px[:, None, :] - POTSDAM_COLORS[None, :, :]).sum(axis=2)
        nearest_idx = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(dists.shape[0]), nearest_idx]
        accept = nearest_dist <= nearest_tol
        if np.any(accept):
            out_flat = out.reshape(-1)
            unknown_idx_flat = np.flatnonzero(unknown_mask.reshape(-1))
            out_flat[unknown_idx_flat[accept]] = POTSDAM_TRAINIDS[nearest_idx[accept]]

    return out


def main() -> None:
    parser = argparse.ArgumentParser("Convert Potsdam color labels to trainId labels")
    parser.add_argument(
        "--root",
        default="/data1/dwp/data/Potsdam/Potsdam_patch",
        help="dataset root containing labels/",
    )
    parser.add_argument("--src-label-dir", default="labels", help="source color label directory")
    parser.add_argument("--dst-label-dir", default="labels_TrainID", help="destination trainId directory")
    parser.add_argument("--nearest-tol", type=int, default=24, help="nearest color tolerance (L1)")
    args = parser.parse_args()

    src_dir = os.path.join(args.root, args.src_label_dir)
    dst_dir = os.path.join(args.root, args.dst_label_dir)
    os.makedirs(dst_dir, exist_ok=True)

    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Source label dir not found: {src_dir}")

    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".png"))
    if not files:
        raise RuntimeError(f"No png labels found in {src_dir}")

    for fname in tqdm(files, desc="Convert labels -> labels_TrainID"):
        src_path = os.path.join(src_dir, fname)
        dst_path = os.path.join(dst_dir, fname)
        arr = np.array(Image.open(src_path))
        trainid = convert_label_rgb_to_trainid(arr, nearest_tol=args.nearest_tol)
        Image.fromarray(trainid).save(dst_path)

    print(f"Done. converted {len(files)} files")
    print(f"Source: {src_dir}")
    print(f"Target: {dst_dir}")


if __name__ == "__main__":
    main()
