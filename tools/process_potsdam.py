import argparse
import os
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

IGNORE = 255

# Potsdam 官方 6 类颜色 -> trainId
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


def get_tile_stem_from_patch_name(label_name: str) -> str:
    """
    从 patch 名字中还原原始 tile 名字。

    兼容：
        top_potsdam_2_10_label_0_0.png
        top_potsdam_2_10_0_0.png

    返回：
        top_potsdam_2_10
    """
    stem = os.path.splitext(os.path.basename(label_name))[0]

    parts = stem.split("_")

    # 如果最后两个字段是 x,y 坐标，则去掉
    if len(parts) >= 2 and parts[-1].isdigit() and parts[-2].isdigit():
        parts = parts[:-2]

    stem = "_".join(parts)

    # 去掉 label / RGBIR 后缀
    stem = stem.replace("_label", "")
    stem = stem.replace("_RGBIR", "")
    stem = stem.replace("_rgbir", "")

    return stem


def convert_label_rgb_to_trainid(
    label_rgb: np.ndarray,
    nearest_tol: int = 100,
    verbose: bool = True,
):
    """
    将 Potsdam 彩色标签转为 trainId 标签图。

    转换规则：
        1. 官方颜色严格匹配 -> 0~5
        2. 未识别颜色 -> 找最近官方颜色
        3. 最近距离 <= nearest_tol -> 映射到最近类别
        4. 最近距离 > nearest_tol -> 255 ignore

    nearest_tol 说明：
        使用 RGB 三通道 L1 距离：
            dist = |r-r0| + |g-g0| + |b-b0|

        例如：
            (6, 218, 217) 接近 (0,255,255)，L1 距离 = 6 + 37 + 38 = 81
            所以 nearest_tol=100 可以恢复这类颜色。
    """
    # ------------------------------------------------------------
    # 情况 1：输入已经是单通道 trainId
    # ------------------------------------------------------------
    if label_rgb.ndim == 2:
        label = label_rgb.astype(np.int64)

        out = np.full(label.shape, IGNORE, dtype=np.uint8)

        valid_mask = (label >= 0) & (label <= 5)
        out[valid_mask] = label[valid_mask].astype(np.uint8)

        ignore_mask = label == IGNORE
        out[ignore_mask] = IGNORE

        bad_mask = ~(valid_mask | ignore_mask)
        if np.any(bad_mask) and verbose:
            bad_values = np.unique(label[bad_mask])
            print(f"[WARN] Found unexpected label ids {bad_values.tolist()} -> set to IGNORE")

        stats = {
            "unknown_colors": 0,
            "recovered_pixels": 0,
            "remain_ignore_pixels": int(np.count_nonzero(out == IGNORE)),
        }
        return out, stats

    # ------------------------------------------------------------
    # 情况 2：RGBA 只取 RGB
    # ------------------------------------------------------------
    if label_rgb.ndim == 3 and label_rgb.shape[2] == 4:
        label_rgb = label_rgb[..., :3]

    if label_rgb.ndim != 3 or label_rgb.shape[2] != 3:
        raise ValueError(
            f"label must be HxWx3 RGB, HxWx4 RGBA, or HxW trainId, got {label_rgb.shape}"
        )

    label_rgb = label_rgb.astype(np.uint8)

    h, w, _ = label_rgb.shape
    out = np.full((h, w), IGNORE, dtype=np.uint8)

    known_mask = np.zeros((h, w), dtype=bool)

    # ------------------------------------------------------------
    # 1. 严格匹配官方颜色
    # ------------------------------------------------------------
    for color, tid in POTSDAM_COLOR_TO_TRAINID.items():
        color_arr = np.array(color, dtype=np.uint8)
        mask = np.all(label_rgb == color_arr, axis=-1)
        out[mask] = tid
        known_mask |= mask

    # ------------------------------------------------------------
    # 2. 对未知颜色做最近官方颜色映射
    # ------------------------------------------------------------
    unknown_mask = ~known_mask

    recovered_pixels = 0
    remain_ignore_pixels = 0
    unknown_color_count = 0

    if np.any(unknown_mask):
        unknown_pixels = label_rgb[unknown_mask].astype(np.int16)  # [N, 3]

        # L1 距离：[N, 6]
        dists = np.abs(
            unknown_pixels[:, None, :] - POTSDAM_COLORS[None, :, :]
        ).sum(axis=2)

        nearest_idx = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(dists.shape[0]), nearest_idx]

        accept = nearest_dist <= nearest_tol

        out_flat = out.reshape(-1)
        unknown_flat_idx = np.flatnonzero(unknown_mask.reshape(-1))

        # 距离足够近：映射到最近官方类别
        if np.any(accept):
            out_flat[unknown_flat_idx[accept]] = POTSDAM_TRAINIDS[nearest_idx[accept]]
            recovered_pixels = int(np.count_nonzero(accept))

        # 距离过远：保持 IGNORE
        remain_ignore_pixels = int(np.count_nonzero(~accept))

        unknown_colors = np.unique(label_rgb[unknown_mask].reshape(-1, 3), axis=0)
        unknown_color_count = len(unknown_colors)

        if verbose:
            print(
                f"[WARN] Found {unknown_color_count} unexpected label colors. "
                f"Recovered pixels={recovered_pixels}, "
                f"remain_ignore_pixels={remain_ignore_pixels}, "
                f"nearest_tol={nearest_tol}"
            )
            print(
                f"[WARN] Example unknown colors: "
                f"{[tuple(map(int, c)) for c in unknown_colors[:20]]}"
            )

    stats = {
        "unknown_colors": unknown_color_count,
        "recovered_pixels": recovered_pixels,
        "remain_ignore_pixels": remain_ignore_pixels,
    }

    return out, stats


def map_label_name_to_rgb_name(label_name: str) -> str:
    """
    兼容旧命名：
        top_potsdam_x_y_label_i_j.png -> top_potsdam_x_y_RGBIR_i_j.png

    如果你的 rgb/nir/label 已经完全同名，可以用 --same-name。
    """
    return label_name.replace("_label_", "_RGBIR_")


def main() -> None:
    parser = argparse.ArgumentParser("Post-process Potsdam_patch for Detectron2/CATSeg")

    parser.add_argument(
        "--patch-root",
        default="/data1/dwp/data/Potsdam/Potsdam_patch",
        help="root containing rgb/nir/label or rgb/nir/labels",
    )
    parser.add_argument(
        "--rgb-dir",
        default="rgb",
        help="RGB patch directory name under patch-root",
    )
    parser.add_argument(
        "--nir-dir",
        default="nir",
        help="NIR patch directory name under patch-root",
    )
    parser.add_argument(
        "--label-dir",
        default="label",
        help="color label directory name under patch-root",
    )
    parser.add_argument(
        "--trainid-dir",
        default="labels_TrainID",
        help="output trainId directory name under patch-root",
    )
    parser.add_argument(
        "--nearest-tol",
        type=int,
        default=100,
        help="nearest color tolerance using RGB L1 distance. "
             "Recommended: 80~120 for polluted Potsdam labels.",
    )
    parser.add_argument(
        "--same-name",
        action="store_true",
        help="Use same filename for rgb/nir/label. "
             "Enable this if rgb/nir/label patches already have identical names.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="for quick debug: process only first N labels; 0 means all",
    )
    parser.add_argument(
        "--quiet-clean",
        action="store_true",
        help="only print warning for labels with unknown colors",
    )

    args = parser.parse_args()

    patch_root = args.patch_root

    rgb_root = os.path.join(patch_root, args.rgb_dir)
    nir_root = os.path.join(patch_root, args.nir_dir)
    label_root = os.path.join(patch_root, args.label_dir)
    trainid_root = os.path.join(patch_root, args.trainid_dir)

    os.makedirs(trainid_root, exist_ok=True)

    if not os.path.isdir(rgb_root):
        raise FileNotFoundError(f"RGB directory not found: {rgb_root}")

    if not os.path.isdir(nir_root):
        raise FileNotFoundError(f"NIR directory not found: {nir_root}")

    if not os.path.isdir(label_root):
        raise FileNotFoundError(f"Label directory not found: {label_root}")

    label_files = sorted(
        f for f in os.listdir(label_root)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    )

    if not label_files:
        raise RuntimeError(f"No label image files found in {label_root}")

    if args.max_files > 0:
        label_files = label_files[: args.max_files]

    done = 0
    skipped_mismatch = 0

    # 用来统计到底是哪几张原图有问题
    tile_problem_counter = defaultdict(int)
    tile_recovered_pixels = defaultdict(int)
    tile_remain_ignore_pixels = defaultdict(int)

    for label_name in tqdm(label_files, desc="Convert color labels -> trainId"):
        if args.same_name:
            rgb_name = label_name
        else:
            rgb_name = map_label_name_to_rgb_name(label_name)

        rgb_name_png = os.path.splitext(rgb_name)[0] + ".png"

        rgb_path = os.path.join(rgb_root, rgb_name)
        nir_path = os.path.join(nir_root, rgb_name)

        if not os.path.isfile(rgb_path):
            rgb_path = os.path.join(rgb_root, rgb_name_png)

        if not os.path.isfile(nir_path):
            nir_path = os.path.join(nir_root, rgb_name_png)

        label_path = os.path.join(label_root, label_name)

        dst_name = os.path.splitext(label_name)[0] + ".png"
        dst_path = os.path.join(trainid_root, dst_name)

        if not (os.path.isfile(rgb_path) and os.path.isfile(nir_path)):
            skipped_mismatch += 1
            print(f"[WARN] pair missing for label: {label_name}")
            print(f"       rgb_path: {rgb_path}")
            print(f"       nir_path: {nir_path}")
            continue

        label_rgb = np.array(Image.open(label_path))

        # 只有真正出现未知颜色时才详细打印
        trainid, stats = convert_label_rgb_to_trainid(
            label_rgb,
            nearest_tol=args.nearest_tol,
            verbose=not args.quiet_clean,
        )

        Image.fromarray(trainid).save(dst_path)

        if stats["unknown_colors"] > 0:
            tile_stem = get_tile_stem_from_patch_name(label_name)
            tile_problem_counter[tile_stem] += 1
            tile_recovered_pixels[tile_stem] += stats["recovered_pixels"]
            tile_remain_ignore_pixels[tile_stem] += stats["remain_ignore_pixels"]

        done += 1

    print("=" * 80)
    print(f"Done. converted labels: {done}")
    print(f"Skipped missing pairs: {skipped_mismatch}")
    print(f"Patch root: {patch_root}")
    print(f"RGB root: {rgb_root}")
    print(f"NIR root: {nir_root}")
    print(f"Color labels: {label_root}")
    print(f"TrainId labels: {trainid_root}")
    print(f"nearest_tol: {args.nearest_tol}")
    print("Detectron2 sem_seg_root should point to labels_TrainID")

    print("=" * 80)
    print("[Problem tile summary]")
    if len(tile_problem_counter) == 0:
        print("No problematic tiles found.")
    else:
        for tile, cnt in sorted(tile_problem_counter.items(), key=lambda x: x[1], reverse=True):
            print(
                f"{tile}: "
                f"problem_patches={cnt}, "
                f"recovered_pixels={tile_recovered_pixels[tile]}, "
                f"remain_ignore_pixels={tile_remain_ignore_pixels[tile]}"
            )


if __name__ == "__main__":
    main()