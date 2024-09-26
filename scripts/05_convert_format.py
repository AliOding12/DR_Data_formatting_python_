import argparse
from pathlib import Path
from tqdm import tqdm
from PIL import Image

from utils import ensure_dir, list_images

def main():
    ap = argparse.ArgumentParser(description="Convert image formats (e.g., TIFF -> PNG).")
    ap.add_argument("--input", required=True, help="Input directory.")
    ap.add_argument("--output", required=True, help="Output directory.")
    ap.add_argument("--to_format", choices=["png", "jpg", "jpeg", "tiff"], default="png")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality if saving as JPG/JPEG.")
    args = ap.parse_args()

    in_root = Path(args.input)
    out_root = ensure_dir(args.output)
    files = list_images(in_root)

    for f in tqdm(files, desc=f"Converting to .{args.to_format}", total=len(files)):
        with Image.open(f) as im:
            rgb = im.convert("RGB")
            out_name = f.with_suffix("." + args.to_format).name
            out_path = out_root / out_name
            if args.to_format in ["jpg", "jpeg"]:
                rgb.save(out_path, quality=args.quality, optimize=True)
            elif args.to_format == "png":
                rgb.save(out_path, optimize=True)
            else:
                rgb.save(out_path)

    print("Done.")

if __name__ == "__main__":
    main()
# Add format conversion script
# Add support for additional formats
