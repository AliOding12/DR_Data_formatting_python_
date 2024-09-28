import argparse
import shutil
from pathlib import Path
from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from utils import ensure_dir, list_images, safe_copy

def infer_class_from_parent(p: Path) -> str:
    # Classification layout expected: <root>/<class>/<file>
    return p.parent.name

def gather_classification(items_dir: Path, labels_csv: Path | None,
                          filename_col: str | None, label_col: str | None) -> pd.DataFrame:
    if labels_csv and labels_csv.exists():
        df = pd.read_csv(labels_csv)
        df["__filename"] = df[filename_col].astype(str).str.replace(r"\.[A-Za-z0-9]+$", "", regex=True)
        files = list_images(items_dir)
        file_map = {f.stem: f for f in files}
        df["__path"] = df["__filename"].map(lambda x: str(file_map.get(x, "")))
        df = df[df["__path"] != ""].copy()
        df["label"] = df[label_col]
        df["path"] = df["__path"]
        return df[["path", "label"]].reset_index(drop=True)
    else:
        files = list_images(items_dir)
        rows = [{"path": str(f), "label": infer_class_from_parent(f)} for f in files]
        return pd.DataFrame(rows)

def split_stratified(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(df, test_size=val_size + test_size, stratify=df["label"], random_state=seed)
    rel_test = test_size / (val_size + test_size) if (val_size + test_size) > 0 else 0.0
    val_df, test_df = train_test_split(temp_df, test_size=rel_test, stratify=temp_df["label"], random_state=seed)
    return train_df, val_df, test_df

def split_pairs(pairs: List[Tuple[Path, Path]], val_size: float, test_size: float, seed: int):
    import random
    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    test = pairs[:n_test]
    val = pairs[n_test:n_test+n_val]
    train = pairs[n_test+n_val:]
    return train, val, test

def main():
    ap = argparse.ArgumentParser(description="Split dataset into train/val/test.")
    ap.add_argument("--input", required=True, help="Input directory.")
    ap.add_argument("--output", required=True, help="Output root.")
    ap.add_argument("--task", required=True, choices=["classification", "segmentation"])
    ap.add_argument("--labels_csv", type=str, default=None, help="CSV with labels (classification).")
    ap.add_argument("--filename_col", type=str, default=None, help="Column with filename/id (no extension ok).")
    ap.add_argument("--label_col", type=str, default=None, help="Column with label (classification).")
    ap.add_argument("--images_dir", type=str, default=None, help="(segmentation) images dir if different from --input")
    ap.add_argument("--masks_dir", type=str, default=None, help="(segmentation) masks dir")
    ap.add_argument("--val_size", type=float, default=0.1)
    ap.add_argument("--test_size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    input_path = Path(args.input)
    out_root = ensure_dir(args.output)

    if args.task == "classification":
        df = gather_classification(input_path, Path(args.labels_csv) if args.labels_csv else None,
                                   args.filename_col, args.label_col)
        tr, va, te = split_stratified(df, args.val_size, args.test_size, args.seed)

        for split_name, split_df in [("train", tr), ("val", va), ("test", te)]:
            for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Copying {split_name}"):
                src = Path(row["path"])
                cls = str(row["label"])
                dst = Path(out_root, split_name, cls, src.name)
                safe_copy(src, dst)

    else:
        # segmentation: input can be images_dir/masks_dir or under input_path/images and input_path/masks
        from utils import match_pairs
        images_dir = Path(args.images_dir) if args.images_dir else input_path / "images"
        masks_dir = Path(args.masks_dir) if args.masks_dir else input_path / "masks"
        pairs = match_pairs(images_dir, masks_dir)
        tr, va, te = split_pairs(pairs, args.val_size, args.test_size, args.seed)
        for split_name, split_list in [("train", tr), ("val", va), ("test", te)]:
            for img, msk in tqdm(split_list, desc=f"Copying {split_name}", total=len(split_list)):
                dst_img = Path(out_root, split_name, "images", img.name)
                dst_msk = Path(out_root, split_name, "masks", msk.name)
                safe_copy(img, dst_img)
                safe_copy(msk, dst_msk)

    print("Done.")

if __name__ == "__main__":
    main()
# Add data splitting script
# Fix bug in data splitting script
# Refactor data splitting and normalization
