# =========================================
# Clean images tiffile
# v40 17.Feb.2026
# Author: Egger
# Removes background of the sclerite TIFF-files. 
# Background regions are detected by intensity thresholding followed by border-based flood filling to isolate true background pixels. The resulting foreground mask is refined using morphological operations and connected-component analysis before being applied to the original image while preserving TIFF metadata.},
# =========================================

import cv2
import numpy as np
from pathlib import Path
import argparse
import tifffile
# ================== CONFIG ==================
TOLERANCE = 40
DILATION_KERNEL = 5
IMAGE_EXTS = {".tif", ".tiff"}
QC_OVERLAY = False   # True = draw green outline, False = clean image only
# ============================================
# =========================
# TIFF Loader
# =========================
def load_tiff_with_metadata(path: Path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        image = page.asarray()  # ← IMPORTANT FIX
        tags = {tag.name: tag.value for tag in page.tags.values()}
    return image, tags
# =========================
# TIFF Writer
# =========================
def save_tiff_with_metadata(
    path: Path,
    img_array,
    tags
):
    tifffile.imwrite(
        path,
        img_array,
        compression="zlib",   # modern, safe compression
        description=tags.get("ImageDescription", None),
        resolution=tags.get("XResolution", None),
    )
# =========================
# Cleaning Logic
# =========================
def process_image(img_path: Path, out_path: Path):
    img, tags = load_tiff_with_metadata(img_path)
    if img is None:
        print(f"⚠️ Could not read {img_path}")
        return
    # Ensure grayscale for processing
    if img.ndim == 3:
        gray = img.mean(axis=2).astype(np.uint8)
    else:
        gray = img.astype(np.uint8)
    # Candidate background
    background_candidate = gray < TOLERANCE
    flood_img = background_candidate.astype(np.uint8) * 255
    h, w = gray.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    # Flood fill from borders
    for x in range(w):
        if flood_img[0, x] == 255:
            cv2.floodFill(flood_img, flood_mask, (x, 0), 128)
        if flood_img[h - 1, x] == 255:
            cv2.floodFill(flood_img, flood_mask, (x, h - 1), 128)
    for y in range(h):
        if flood_img[y, 0] == 255:
            cv2.floodFill(flood_img, flood_mask, (0, y), 128)
        if flood_img[y, w - 1] == 255:
            cv2.floodFill(flood_img, flood_mask, (w - 1, y), 128)
    # Invert → foreground
    background_mask = (flood_img == 128).astype(np.uint8) * 255
    sclerite_mask = cv2.bitwise_not(background_mask)
    # Edge protection
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (DILATION_KERNEL, DILATION_KERNEL)
    )
    sclerite_mask = cv2.dilate(sclerite_mask, kernel, 1)
    # Keep largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        sclerite_mask, connectivity=8
    )
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        clean_mask = np.zeros_like(sclerite_mask)
        clean_mask[labels == largest_label] = 255
        sclerite_mask = clean_mask
    # Apply mask to original image
    if img.ndim == 3:
        result = img.copy()
        for c in range(result.shape[2]):
            result[:, :, c] = cv2.bitwise_and(
                result[:, :, c],
                result[:, :, c],
                mask=sclerite_mask
            )
    else:
        result = cv2.bitwise_and(img, img, mask=sclerite_mask)
    # QC overlay
    if QC_OVERLAY:
        contours, _ = cv2.findContours(
            sclerite_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(
            overlay,
            contours,
            contourIdx=-1,
            color=(0, 255, 0),
            thickness=2
        )
        result = overlay
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_tiff_with_metadata(
        out_path,
        result,
        tags
    )
# =========================
# CLI
# =========================
def main():
    parser = argparse.ArgumentParser(
        description="Remove background from coral sclerite images (TIFF-native)"
    )
    parser.add_argument("input_dir", help="Input TIFF folder")
    args = parser.parse_args()
    input_root = Path(args.input_dir).resolve()
    if not input_root.exists():
        raise FileNotFoundError(f"Input directory not found: {input_root}")
    output_root = input_root.with_name(input_root.name + "_cleaned")
    files = [
        p for p in input_root.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS
    ]
    print(f"Processing {len(files)} images...")
    print(f"Input : {input_root}")
    print(f"Output: {output_root}")
    for img_path in files:
        rel_path = img_path.relative_to(input_root)
        out_path = output_root / rel_path
        process_image(img_path, out_path)
    print("✅ Done.")
if __name__ == "__main__":
    main()
