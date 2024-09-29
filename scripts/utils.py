import os
import shutil
import hashlib
from pathlib import Path
from typing import Tuple, Iterable, Dict, List, Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def list_images(root: str | Path, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")) -> List[Path]:
    root = Path(root)
    return [p for p in root.rglob("*") if p.suffix.lower() in exts and p.is_file()]

def safe_copy(src: Path, dst: Path):
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)

def read_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")

def read_mask(path: str | Path, mode="L") -> Image.Image:
    return Image.open(path).convert(mode)

def image_md5(path: str | Path, chunk_size=1 << 20) -> str:
    m = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            m.update(chunk)
    return m.hexdigest()

def is_image_ok(path: str | Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()  # quick check
        # reopen fully to catch lazy loaders
        with Image.open(path) as _:
            _.transpose(Image.FLIP_LEFT_RIGHT)
        return True
    except (UnidentifiedImageError, OSError):
        return False

def minmax_normalize(np_img: np.ndarray) -> np.ndarray:
    return (np_img / 255.0).astype(np.float32)

def zscore_normalize(np_img: np.ndarray, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) -> np.ndarray:
    x = np_img.astype(np.float32) / 255.0
    mean = np.array(mean).reshape(1, 1, 3)
    std = np.array(std).reshape(1, 1, 3)
    return (x - mean) / std

def resize_image(im: Image.Image, size: Tuple[int, int]) -> Image.Image:
    return im.resize(size, resample=Image.BILINEAR)

def resize_mask(msk: Image.Image, size: Tuple[int, int]) -> Image.Image:
    # nearest to preserve labels
    return msk.resize(size, resample=Image.NEAREST)

def match_pairs(images_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path]]:
    """Match by base name regardless of extension."""
    images = list_images(images_dir)
    masks = list_images(masks_dir)
    mask_map: Dict[str, Path] = {m.stem: m for m in masks}
    pairs = []
    for img in images:
        m = mask_map.get(img.stem)
        if m:
            pairs.append((img, m))
    return pairs
# Add utility functions for data processing
# Add data loading helpers to utils
# Add logging utilities
# Fix logging format in utils
