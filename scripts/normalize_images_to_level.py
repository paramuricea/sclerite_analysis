# =========================================
# Normalize_images_to_level
# v5 20.Feb.2026
# Author: Egger
# Batch normalizates the microscopy images. 
# Image intensity normalization is performed with percentile-based scaling and adaptive histogram equalization (CLAHE). 
# Images are converted to grayscale and intensity values are rescaled to an 8-bit range after clipping to predefine percentile or absolute thresholds. 
# Normalized images are exported while preserving the original directory structure and optional TIFF metadata.}
# =========================================

import argparse
from pathlib import Path
from PIL import Image, TiffImagePlugin
import numpy as np
import cv2
import sys
# ==========================================================
# Normalization Methods
# ==========================================================
def normalize_minmax(img):
    img = img.astype(np.float32)
    img -= img.min()
    img /= (img.max() + 1e-8)
    return (img * 255).astype(np.uint8)
def normalize_percentile(img, low=1, high=99):
    img = img.astype(np.float32)
    p_low, p_high = np.percentile(img, (low, high))
    img = np.clip(img, p_low, p_high)
    img = (img - p_low) / (p_high - p_low + 1e-8)
    return (img * 255).astype(np.uint8)
def normalize_clahe(img, clip_limit=2.0, tile_grid=(8, 8)):
    img8 = normalize_minmax(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img8)
def normalize_absolute(img, low, high):
    img = img.astype(np.float32)
    if high <= low:
        raise ValueError("High threshold must be greater than low threshold")
    img = np.clip(img, low, high)
    img = (img - low) / (high - low)
    return (img * 255).astype(np.uint8)
# ==========================================================
# Image Loader (Any Format; preserves TIFF tags if TIFF)
# ==========================================================
TIFF_EXTS = {".tif", ".tiff"}
def load_image_with_optional_tiff_metadata(path: Path):
    im = Image.open(path)
    is_tiff = path.suffix.lower() in TIFF_EXTS
    original_tags = None
    if is_tiff and hasattr(im, "tag_v2"):
        original_tags = im.tag_v2
    # Convert indexed / palette to grayscale safely
    if im.mode == "P":
        im = im.convert("L")
    # Ensure grayscale for consistent processing
    if im.mode not in ("L", "I;16", "I"):
        im = im.convert("L")
    img = np.array(im)
    return img, original_tags, is_tiff
# ==========================================================
# Save (preserve TIFF tags only if input was TIFF)
# ==========================================================
def save_output_image(dst: Path, img_uint8: np.ndarray, original_tags, keep_tiff_metadata: bool, out_format: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = Image.fromarray(img_uint8, mode="L")
    out_format = out_format.upper()
    if out_format == "TIFF":
        if keep_tiff_metadata and original_tags is not None:
            tiffinfo = TiffImagePlugin.ImageFileDirectory_v2()
            for tag, value in original_tags.items():
                try:
                    tiffinfo[tag] = value
                except Exception:
                    pass
            out.save(dst, format="TIFF", tiffinfo=tiffinfo, compression=None)
        else:
            out.save(dst, format="TIFF", compression=None)
        return
    # Non-TIFF outputs: no metadata handling requested
    if out_format in ("JPEG", "JPG"):
        out.save(dst, format="JPEG", quality=95)
    else:
        out.save(dst, format=out_format)
# ==========================================================
# Processing
# ==========================================================
def process_image(src: Path, dst: Path, method: str, low: float, high: float, clahe_clip: float, keep_tiff_metadata: bool, out_format: str):
    img, original_tags, is_tiff = load_image_with_optional_tiff_metadata(src)
    # If RGB somehow came through (shouldn't after convert), convert again
    if img.ndim == 3:
        img = img.mean(axis=2)
    if method == "absolute":
        img_norm = normalize_absolute(img, low, high)
    elif method == "absolute+clahe":
        tmp = normalize_absolute(img, low, high)
        img_norm = normalize_clahe(tmp, clahe_clip)
    elif method == "percentile":
        img_norm = normalize_percentile(img, low, high)
    elif method == "clahe":
        img_norm = normalize_clahe(img, clahe_clip)
    elif method == "percentile+clahe":
        tmp = normalize_percentile(img, low, high)
        img_norm = normalize_clahe(tmp, clahe_clip)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    save_output_image(
        dst,
        img_norm,
        original_tags=original_tags,
        keep_tiff_metadata=(keep_tiff_metadata and is_tiff),
        out_format=out_format
    )
def compute_global_thresholds(files, low_percent, high_percent):
    lows = []
    highs = []
    print("Computing automatic thresholds...")
    for f in files:
        img, _, _ = load_image_with_optional_tiff_metadata(f)
        if img.ndim == 3:
            img = img.mean(axis=2)
        img = img.astype(np.float32)
        p_low, p_high = np.percentile(img, (low_percent, high_percent))
        lows.append(p_low)
        highs.append(p_high)
    global_low = float(np.median(lows))
    global_high = float(np.median(highs))
    print(f"Suggested global low:  {global_low:.2f}")
    print(f"Suggested global high: {global_high:.2f}")
    return global_low, global_high
# ==========================================================
# CLI
# ==========================================================
def main():
    parser = argparse.ArgumentParser(description="Batch normalize images (TIFF/PNG/JPG/...)")
    parser.add_argument("--input", required=True, help="Input root folder")
    parser.add_argument("--output", required=True, help="Output root folder")
    parser.add_argument("--method", default="absolute",
                        choices=["absolute", "percentile", "clahe", "percentile+clahe", "absolute+clahe"])
    parser.add_argument("--low", type=float, default=1, help="Lower percentile or absolute low")
    parser.add_argument("--high", type=float, default=99, help="Upper percentile or absolute high")
    parser.add_argument("--clahe_clip", type=float, default=2.0, help="CLAHE clip limit")
    parser.add_argument("--suffix", default="-norm", help="Suffix appended to filename")
    parser.add_argument("--auto_threshold", action="store_true",
                        help="For absolute methods: suggest global low/high as median of per-image percentiles")
    parser.add_argument("--keep_format", action="store_true",
                        help="Keep original file format for output (default: write everything as TIFF)")
    parser.add_argument("--preserve_tiff_metadata", action="store_true",
                        help="Preserve TIFF metadata when input is TIFF (ignored for non-TIFF)")
    args = parser.parse_args()
    input_root = Path(args.input)
    output_root = Path(args.output)
    if not input_root.exists():
        print("Input folder does not exist.")
        sys.exit(1)
    # Accept any common image format and recurse into subfolders
    patterns = ["*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"]
    files = []
    for pat in patterns:
        files.extend(input_root.rglob(pat))
    files = sorted(set(files))
    print(f"Found {len(files)} image files.")
    if len(files) == 0:
        print("No images found. Check your input path and extensions.")
        sys.exit(0)
    if args.auto_threshold:
        if args.method not in ["absolute", "absolute+clahe"]:
            print("Auto threshold only works with absolute methods.")
            sys.exit(1)
        global_low, global_high = compute_global_thresholds(files, args.low, args.high)
        args.low = global_low
        args.high = global_high
    for src in files:
        rel = src.relative_to(input_root)
        dst_folder = output_root / rel.parent
        dst_folder.mkdir(parents=True, exist_ok=True)
        # Output filename
        new_stem = rel.stem + args.suffix
        if args.keep_format:
            # Keep original extension
            out_ext = rel.suffix.lower()
            out_format = Image.registered_extensions().get(out_ext, None)
            # fallback if unknown
            if out_format is None:
                out_format = "TIFF"
                out_ext = ".tif"
        else:
            out_format = "TIFF"
            out_ext = ".tif"
        dst = dst_folder / f"{new_stem}{out_ext}"
        print(f"Processing {src.relative_to(input_root)} -> {dst.relative_to(output_root)}")
        process_image(
            src=src,
            dst=dst,
            method=args.method,
            low=args.low,
            high=args.high,
            clahe_clip=args.clahe_clip,
            keep_tiff_metadata=args.preserve_tiff_metadata,
            out_format=out_format
        )
    print("All done.")
if __name__ == "__main__":
    main()
