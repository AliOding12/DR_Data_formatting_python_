import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
from PIL import Image

from utils import ensure_dir, list_images, read_image, read_mask, resize_image, resize_mask, minmax_normalize, zscore_normalize

def save_numpy_to_image(x: np.ndarray, out_path: Path):
    # expects x in [0,1] or any float; convert back to uint8 for saving
    x = np.clip(x, 0, 1)
    x = (x * 255.0).astype(np.uint8)
    im = Image.fromarray(x)
    im.save(out_path)

def main():
    ap = argparse.ArgumentParser(description="Resize and normalize images (and optionally masks).")
    ap.add_argument("--input", required=True, help="Input directory (classification split or segmentation split).")
    ap.add_argument("--output", required=True, help="Output directory.")
    ap.add_argument("--img_size", nargs=2, type=int, default=[512, 512], help="Width Height.")
    ap.add_argument("--normalize", choices=["none", "minmax", "zscore"], default="minmax")
    ap.add_argument("--mean", nargs=3, type=float, default=[0.485, 0.456, 0.406])
    ap.add_argument("--std", nargs=3, type=float, default=[0.229, 0.224, 0.225])
    ap.add_argument("--mode", choices=["classification", "segmentation"], default="classification")
    args = ap.parse_args()

    in_root = Path(args.input)
    out_root = ensure_dir(args.output)
    size = (args.img_size[0], args.img_size[1])

    if args.mode == "classification":
        # Expecting class-subfolders
        class_dirs = [p for p in in_root.iterdir() if p.is_dir()]
        for cdir in class_dirs:
            out_cdir = ensure_dir(out_root / cdir.name)
            files = list_images(cdir)
            for f in tqdm(files, desc=f"Resizing {cdir.name}", total=len(files)):
                im = read_image(f)
                im = resize_image(im, size)
                arr = np.array(im)
                if args.normalize == "minmax":
                    arr = minmax_normalize(arr)
                elif args.normalize == "zscore":
                    arr = zscore_normalize(arr, args.mean, args.std)
                else:
                    arr = arr.astype(np.uint8)
                    im = Image.fromarray(arr)
                    im.save(out_cdir / f.name)
                    continue
                save_numpy_to_image(arr, out_cdir / f.name)

    else:
        # segmentation: expect images/ and masks/
        in_img = in_root / "images"
        in_msk = in_root / "masks"
        out_img = ensure_dir(out_root / "images")
        out_msk = ensure_dir(out_root / "masks")

        img_files = list_images(in_img)
        for f in tqdm(img_files, desc="Resizing images", total=len(img_files)):
            im = read_image(f)
            im = resize_image(im, size)
            arr = np.array(im)
            if args.normalize == "minmax":
                arr = minmax_normalize(arr)
                save_numpy_to_image(arr, out_img / f.name)
            elif args.normalize == "zscore":
                arr = zscore_normalize(arr, args.mean, args.std)
                save_numpy_to_image(arr, out_img / f.name)
            else:
                im.save(out_img / f.name)

        mask_files = list_images(in_msk)
        for f in tqdm(mask_files, desc="Resizing masks", total=len(mask_files)):
            m = read_mask(f, mode="L")
            m = resize_mask(m, size)
            m.save(out_msk / f.name)

    print("Done.")

if __name__ == "__main__":
    main()
# Add resize and normalization script
# Optimize resize and normalization
# Refactor data splitting and normalization
