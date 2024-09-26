import argparse
from pathlib import Path
from collections import defaultdict
import random
from tqdm import tqdm

from utils import ensure_dir, list_images, safe_copy

def main():
    ap = argparse.ArgumentParser(description="Balance classes by oversampling or downsampling (copy-based).")
    ap.add_argument("--input", required=True, help="Input directory with class subfolders.")
    ap.add_argument("--strategy", choices=["oversample", "downsample"], required=True)
    ap.add_argument("--target_per_class", type=int, default=None, help="If set, force this many per class.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    root = Path(args.input)
    class_dirs = [p for p in root.iterdir() if p.is_dir()]

    dist = {}
    files_by_class = {}
    for c in class_dirs:
        files = list_images(c)
        files_by_class[c.name] = files
        dist[c.name] = len(files)

    if args.target_per_class is None:
        if args.strategy == "oversample":
            target = max(dist.values())
        else:
            target = min(dist.values())
    else:
        target = args.target_per_class

    # Output in a sibling folder with suffix
    out_root = ensure_dir(root.parent / f"{root.name}_{args.strategy}_{target}")
    for cls, files in files_by_class.items():
        out_cls = ensure_dir(out_root / cls)
        n = len(files)
        if args.strategy == "oversample":
            if n >= target:
                # just copy first target
                sel = random.sample(files, target)
                for f in tqdm(sel, desc=f"Copy {cls}"):
                    safe_copy(f, out_cls / f.name)
            else:
                # copy all and then sample with replacement
                for f in tqdm(files, desc=f"Copy base {cls}"):
                    safe_copy(f, out_cls / f.name)
                need = target - n
                for i in tqdm(range(need), desc=f"Oversample {cls}"):
                    f = random.choice(files)
                    new_name = f.stem + f"__dup{i}" + f.suffix
                    safe_copy(f, out_cls / new_name)
        else:
            # downsample
            if n <= target:
                for f in tqdm(files, desc=f"Copy {cls}"):
                    safe_copy(f, out_cls / f.name)
            else:
                sel = random.sample(files, target)
                for f in tqdm(sel, desc=f"Downsample {cls}"):
                    safe_copy(f, out_cls / f.name)

    print("Done. Output:", out_root)

if __name__ == "__main__":
    main()
# Add class balancing script
# Enhance class balancing with oversampling
