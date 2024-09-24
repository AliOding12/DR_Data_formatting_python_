import argparse
from pathlib import Path
from typing import List
import numpy as np
from tqdm import tqdm
from PIL import Image

from utils import ensure_dir, list_images, match_pairs, resize_image, resize_mask, read_image, read_mask

def remap_to_binary(msk: Image.Image, foreground_values: List[int] | None) -> Image.Image:
    arr = np.array(msk)
    if foreground_values is None:
        # Everything > 0 is foreground
        arr = (arr > 0).astype(np.uint8) * 255
    else:
        fg = np.isin(arr, np.array(foreground_values))
        arr = fg.astype(np.uint8) * 255
    return Image.fromarray(arr, mode="L")

def remap_to_multiclass(msk: Image.Image, mapping: dict) -> Image.Image:
    arr = np.array(msk)
    out = np.zeros_like(arr, dtype=np.uint8)
    for src_val, dst_val in mapping.items():
        out[arr == int(src_val)] = int(dst_val)
    return Image.fromarray(out, mode="L")

def main():
    ap = argparse.ArgumentParser(description="Align masks with images and optionally resize/remap.")
    ap.add_argument("--images", required=True, help="Images directory.")
    ap.add_argument("--masks", required=True, help="Masks directory.")
    ap.add_argument("--output", required=True, help="Output root.")
    ap.add_argument("--img_size", nargs=2, type=int, default=[512, 512], help="Width Height for resizing.")
    ap.add_argument("--binary", action="store_true", help="If set, create binary masks.")
    ap.add_argument("--foreground_values", nargs="*", type=int, default=None, help="Values treated as foreground (binary mode).")
    ap.add_argument("--multiclass_map", type=str, default=None, help='Mapping like "0:0,128:1,255:2"')
    args = ap.parse_args()

    img_dir = Path(args.images)
    msk_dir = Path(args.masks)
    out_root = Path(args.output)
    out_img = ensure_dir(out_root / "images")
    out_msk = ensure_dir(out_root / "masks")

    pairs = match_pairs(img_dir, msk_dir)
    size = (args.img_size[0], args.img_size[1])

    mapping = None
    if args.multiclass_map:
        mapping = {}
        for kv in args.multiclass_map.split(","):
            k, v = kv.split(":")
            mapping[int(k)] = int(v)

    for img, msk in tqdm(pairs, desc="Aligning"):
        im = read_image(img)
        mk = read_mask(msk, mode="L")

        im = resize_image(im, size)
        mk = resize_mask(mk, size)

        if args.binary:
            mk = remap_to_binary(mk, args.foreground_values)
        elif mapping is not None:
            mk = remap_to_multiclass(mk, mapping)

        im.save(out_img / img.name)
        mk.save(out_msk / msk.name)

    print("Done.")

if __name__ == "__main__":
    main()
# Add mask alignment script for segmentation
# Improve mask alignment accuracy
