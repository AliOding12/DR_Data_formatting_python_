import argparse
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from PIL import Image
import imagehash

from utils import ensure_dir, list_images, is_image_ok, image_md5, safe_copy

def main():
    ap = argparse.ArgumentParser(description="Clean dataset: detect corrupted and duplicate images.")
    ap.add_argument("--input", required=True, help="Input directory (class folders or images/masks).")
    ap.add_argument("--reject_dir", default="rejected", help="Where to move bad files.")
    ap.add_argument("--check_corrupted", action="store_true")
    ap.add_argument("--check_duplicates", action="store_true")
    ap.add_argument("--hash_type", choices=["md5", "ahash", "phash", "dhash", "whash"], default="ahash")
    args = ap.parse_args()

    root = Path(args.input)
    rej_root = ensure_dir(args.reject_dir)

    files = list_images(root)

    # 1) Corrupted
    if args.check_corrupted:
        for f in tqdm(files, desc="Checking corrupted"):
            if not is_image_ok(f):
                dst = rej_root / "corrupted" / f.name
                safe_copy(f, dst)
                f.unlink(missing_ok=True)

    # refresh file list
    files = list_images(root)

    # 2) Duplicates
    if args.check_duplicates:
        buckets = defaultdict(list)
        if args.hash_type == "md5":
            for f in tqdm(files, desc="MD5 hashing"):
                buckets[image_md5(f)].append(f)
        else:
            hasher = {
                "ahash": imagehash.average_hash,
                "phash": imagehash.phash,
                "dhash": imagehash.dhash,
                "whash": imagehash.whash
            }[args.hash_type]
            for f in tqdm(files, desc="Perceptual hashing"):
                try:
                    with Image.open(f) as im:
                        h = str(hasher(im))
                    buckets[h].append(f)
                except Exception:
                    # treat as corrupted
                    dst = rej_root / "corrupted" / f.name
                    safe_copy(f, dst)
                    f.unlink(missing_ok=True)

        for h, group in buckets.items():
            if len(group) > 1:
                # keep first, move others
                for dup in group[1:]:
                    dst = rej_root / "duplicates" / dup.name
                    safe_copy(dup, dst)
                    dup.unlink(missing_ok=True)

    print("Done.")

if __name__ == "__main__":
    main()
# Add data cleaning script
# Add outlier detection to cleaning script
