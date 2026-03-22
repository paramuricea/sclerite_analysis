# =========================================
# Sclerite segmenter tiffile
# v3 08.Mar.2026
# Author: Egger
# Segments individual sclerites and crops the images. 
# Bright objects are detected by intensity thresholding, and contours within a predefined area range are extracted as candidate sclerites. Each object is cropped with padding from the original image and exported as a separate TIFF file while preserving metadata.},
# =========================================

import cv2
import numpy as np
from pathlib import Path
import tifffile
# =========================
# Adjustable parameters
# =========================
MIN_AREA = 500
MAX_AREA = 400000
PADDING = 10  # pixels
INPUT_DIR = "PP-2511/cal/norm"
OUTPUT_DIR = "sclerite_crops-2/PP-2511"
DEBUG_DIR = "segmentation_debug"
IMAGE_EXTENSIONS = {".tif", ".tiff"}
# =========================
# Load TIFF with full metadata
# =========================
def load_tiff_with_metadata(path: Path):
    with tifffile.TiffFile(path) as tif:
        image = tif.asarray()
        page = tif.pages[0]
        # Extract full tag dictionary
        tags = {tag.name: tag.value for tag in page.tags.values()}
    return image, tags
# =========================
# Save TIFF preserving metadata
# =========================
def save_tiff_with_metadata(
    path: Path,
    img_array,
    tags
):
    tifffile.imwrite(
        path,
        img_array,
        description=tags.get("ImageDescription", None),
        resolution=tags.get("XResolution", None),
    )
# =========================
# Core segmentation function
# =========================
def segment_and_save(image_path: Path):
    label_name = image_path.stem
    image, tags = load_tiff_with_metadata(image_path)
    if image is None:
        print(f"⚠️ Could not read image: {image_path}")
        return
    # Ensure grayscale for segmentation
    if image.ndim == 3:
        gray = image.mean(axis=2).astype(np.uint8)
    else:
        gray = image.astype(np.uint8)
    h_img, w_img = gray.shape
    debug_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # Binary mask: sclerites are bright on black
    _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    out_dir = Path(OUTPUT_DIR) / label_name
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(DEBUG_DIR).mkdir(exist_ok=True)
    count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if MIN_AREA < area < MAX_AREA:
            x, y, w, h = cv2.boundingRect(contour)
            # Apply padding safely
            x_pad = max(x - PADDING, 0)
            y_pad = max(y - PADDING, 0)
            x2_pad = min(x + w + PADDING, w_img)
            y2_pad = min(y + h + PADDING, h_img)
            cropped = image[y_pad:y2_pad, x_pad:x2_pad]
            count += 1
            out_path = out_dir / f"{label_name}_sclerite_{count:04d}.tif"
            save_tiff_with_metadata(
                out_path,
                cropped,
                tags
            )
            # Draw rectangle on debug image
            cv2.rectangle(
                debug_img,
                (x_pad, y_pad),
                (x2_pad, y2_pad),
                (0, 255, 0),
                2
            )
    debug_path = Path(DEBUG_DIR) / f"{label_name}_debug.png"
    cv2.imwrite(str(debug_path), debug_img)
    print(f"✅ {label_name}: saved {count} sclerites")
# =========================
# Main loop (no subfolders)
# =========================
if __name__ == "__main__":
    INPUT_DIR = Path(INPUT_DIR)
    images = [
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    print(f"🔍 Found {len(images)} images")
    for img_path in images:
        segment_and_save(img_path)
    print("🎉 All images processed.")
