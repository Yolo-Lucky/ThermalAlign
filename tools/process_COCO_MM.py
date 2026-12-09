import os
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# ==========================
# 配置
# ==========================
ROOT = Path("/data1/dwp/data/coco/coco")          # TODO: 改成你的 COCO_MM 根目录
SRC_MASK_DIR = ROOT / "masks"            # 原始 mask（稀疏 ID）
DST_MASK_DIR = ROOT / "masks_trainId"    # 输出的 trainId mask（连续 ID）

IGNORE_LABEL = 255                       # COCO-Stuff 中的 ignore 像素值

DST_MASK_DIR.mkdir(parents=True, exist_ok=True)


# ==========================
# 第一步：统计所有 mask 中的全局 ID
# ==========================
def collect_global_ids(mask_dir: Path):
    all_ids = set()
    mask_files = [f for f in os.listdir(mask_dir) if f.lower().endswith(".png")]
    print(f"[Step1] Found {len(mask_files)} mask files in {mask_dir}")

    for name in tqdm(mask_files, desc="Scanning IDs"):
        p = mask_dir / name
        try:
            mask = Image.open(p)
            arr = np.array(mask, dtype=np.int32)
            unique_ids = np.unique(arr)
            all_ids.update(unique_ids.tolist())
        except Exception as e:
            print(f"[Warning] Failed to read {p}: {e}")
            continue

    # 去掉 ignore_label (255) 不参与类别映射
    if IGNORE_LABEL in all_ids:
        all_ids.remove(IGNORE_LABEL)

    dataset_ids = sorted(all_ids)
    print(f"[Step1] Unique dataset IDs (without {IGNORE_LABEL}):")
    print(dataset_ids)
    print(f"[Step1] Num classes = {len(dataset_ids)}")
    return dataset_ids


# ==========================
# 第二步：构建 old_id -> new_id 映射
# ==========================
def build_id_mapping(dataset_ids):
    """
    dataset_ids: 排序后的原始 ID 列表，比如 [0,1,2,3,4,5,...,181] (中间有洞)
    映射为 0..K-1 的连续 TrainID
    """
    id_map = {old_id: new_id for new_id, old_id in enumerate(dataset_ids)}
    print("[Step2] ID mapping (old_id -> new_id):")
    for old_id, new_id in id_map.items():
        print(f"  {old_id} -> {new_id}")
    print(f"[Step2] Total classes (K) = {len(id_map)}")
    return id_map


# ==========================
# 第三步：用映射重写所有 mask
# ==========================
def remap_and_save_masks(src_dir: Path, dst_dir: Path, id_map: dict):
    mask_files = [f for f in os.listdir(src_dir) if f.lower().endswith(".png")]
    print(f"[Step3] Remapping {len(mask_files)} masks to {dst_dir}")

    for name in tqdm(mask_files, desc="Remapping masks"):
        src_path = src_dir / name
        dst_path = dst_dir / name

        try:
            mask = Image.open(src_path)
            arr = np.array(mask, dtype=np.int32)

            # 初始化为 IGNORE_LABEL
            new_arr = np.full_like(arr, fill_value=IGNORE_LABEL, dtype=np.uint8)

            # 对每个 old_id 按映射赋新值
            for old_id, new_id in id_map.items():
                new_arr[arr == old_id] = new_id

            # 255（IGNORE_LABEL）保持不变
            # 如果原图里本来就有 255，这里 new_arr 初始化就是 255，所以正常

            out = Image.fromarray(new_arr.astype(np.uint8), mode="L")
            out.save(dst_path)
        except Exception as e:
            print(f"[Warning] Failed to process {src_path}: {e}")
            continue

    print("[Step3] Done remapping all masks.")


def main():
    # Step1: 统计原始 id
    dataset_ids = collect_global_ids(SRC_MASK_DIR)

    # Step2: 构建连续 TrainID 映射
    id_map = build_id_mapping(dataset_ids)

    # Step2.5: 把映射保存一下，后面对齐类别名/调色板会用到
    mapping_path = ROOT / "id_mapping_coco_mm.json"
    with open(mapping_path, "w") as f:
        json.dump(
            {
                "dataset_ids": dataset_ids,  # 原始 id 列表（有序）
                "id_map": id_map,           # old_id -> new_id
                "ignore_label": IGNORE_LABEL,
                "num_classes": len(dataset_ids),
            },
            f,
            indent=2,
        )
    print(f"[Step2] Saved mapping to {mapping_path}")

    # Step3: 重写所有 mask
    remap_and_save_masks(SRC_MASK_DIR, DST_MASK_DIR, id_map)

    print("All done. You can now use 'masks_trainId' in Detectron2.")


if __name__ == "__main__":
    main()
