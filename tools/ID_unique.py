import os
import numpy as np
from PIL import Image
from tqdm import tqdm

LABEL_DIR = "/leonardo_work/IscrC_GenAdapt/datasets/Depth_data/SUNRGBD/labels/"
LABEL_DIR = "/leonardo_work/IscrC_GenAdapt/datasets/Depth_data/NYUDepthv2/Label/"
LABEL_DIR = "/data/zd/dwp/dataset/MFNet/labels"
LABEL_DIR = "/data/zd/dwp/dataset/KPdataset_concise/labels/"
LABEL_DIR = "/data/zd/data/multimodal_dataset/MCubeSNet/SS"
LABEL_DIR = "/data/zd/data/multimodal_dataset/MCubeSNet/GT"
LABEL_DIR = "/data/zd/dwp/dataset/SUNRGBD/labels_trainid"
LABEL_DIR = "/data/zd/dwp/dataset/idd20k/valid/labels"

#LABEL_DIR = "/data/zd/dwp/dataset/NYUDepthv2/Label_trainid"


def load_label(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".png", ".jpg", ".jpeg"]:
        return np.array(Image.open(path))
    elif ext in [".npy"]:
        return np.load(path)
    else:
        return None

def main():
    all_ids = set()
    files = sorted(os.listdir(LABEL_DIR))

    for fname in tqdm(files, desc="Processing labels"):
        fpath = os.path.join(LABEL_DIR, fname)
        arr = load_label(fpath)
        if arr is None:
            print(f"[Skip] unsupported file: {fname}")
            continue

        ids = np.unique(arr)
        all_ids.update(ids.tolist())

    print("\n============================")
    print("  UNIQUE LABEL IDS FOUND")
    print("============================")
    print(sorted(all_ids))

    print("\nTotal unique classes:", len(all_ids))

if __name__ == "__main__":
    main()
