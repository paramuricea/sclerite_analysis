#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# =========================================
# Arrange_sclerite_canvases
# v5 03.Mar.2026
# Author: Egger
# Used for sclerite image standardization and visualization}. 
# The script aligns individual sclerite images and arranges them into standardized visual plates. 
# Each sclerite is rotated according to its principal morphological axis determined by principal component analysis (PCA), ensuring consistent vertical alignment. 
# Orientation is standardized by enforcing that the larger mass of the sclerite is positioned in the lower half of the image; 
# for curved sclerite classes, curvature analysis ensures a consistent opening direction.
# Images are tightly cropped and sorted by estimated major-axis length before being packed into composite canvases for each sclerite class and species. 
# The resulting plates include scale bars.}
# =========================================

import os
import re
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
# -----------------------------
# Helpers (subset)
# -----------------------------
RIGHT_PANEL_WIDTH = 600
#BOW_ALIGN_KEYWORDS = {"collar", "hockey"}
BOW_ALIGN_KEYWORDS = {"collar"}
def tight_crop(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    coords = cv2.findNonZero((img_gray > 0).astype(np.uint8))
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    return img[y:y+h, x:x+w]
def extract_number(filename: str):
    numbers = re.findall(r"\d+", filename)
    return tuple(map(int, numbers)) if numbers else (float("inf"),)
def bow_should_open_right(rot_u8: np.ndarray,
                          n_bins: int = 80,
                          min_points: int = 25,
                          curvature_eps: float = 1e-4):
    ys, xs = np.where(rot_u8 > 0)
    if ys.size < min_points:
        return None
    y_min, y_max = ys.min(), ys.max()
    if y_max <= y_min:
        return None
    bins = np.linspace(y_min, y_max, n_bins + 1)
    y_cent, x_cent = [], []
    for i in range(n_bins):
        mask = (ys >= bins[i]) & (ys < bins[i + 1])
        if np.count_nonzero(mask) < max(5, min_points // 10):
            continue
        y_cent.append(np.mean(ys[mask]))
        x_cent.append(np.mean(xs[mask]))
    if len(y_cent) < 10:
        return None
    y_cent = np.array(y_cent, dtype=np.float64)
    x_cent = np.array(x_cent, dtype=np.float64)
    # center y to make 'a' meaningful
    y0 = y_cent - np.mean(y_cent)
    try:
        a, b, c = np.polyfit(y0, x_cent, deg=2)
    except Exception:
        return None
    # if curvature is basically zero, don't decide
    if abs(a) < curvature_eps:
        return None
    # IMPORTANT: sign(a) tells opening direction
    # a > 0 -> "(" open RIGHT; a < 0 -> ")" open LEFT
    return (a > 0)
def align_and_orient(img: np.ndarray, class_name: str,
                     return_overlay: bool = False, draw_overlay: bool = False):
    """Return dict with rotated + maj axis + overlay (optional)."""
    _, binary = cv2.threshold(img, 1, 255, cv2.THRESH_BINARY)
    coords = np.column_stack(np.where(binary > 0))
    if coords.shape[0] < 2:
        return None
    coords = coords.astype(np.float64)
    coords -= coords.mean(axis=0)
    cov = np.cov(coords.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    main_axis = eigvecs[:, np.argmax(eigvals)]
    angle_rad = np.arctan2(main_axis[0], main_axis[1])
    angle_deg = np.degrees(angle_rad) - 90
    h, w = img.shape
    diag_len = int(np.ceil(np.sqrt(h**2 + w**2)))
    padded = np.zeros((diag_len, diag_len), dtype=np.uint8)
    oy = (diag_len - h) // 2
    ox = (diag_len - w) // 2
    padded[oy:oy+h, ox:ox+w] = img
    center = (diag_len // 2, diag_len // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(padded, M, (diag_len, diag_len), flags=cv2.INTER_NEAREST, borderValue=0)
    # -----------------------------------
    # 1) Enforce big area down (ALL)
    # -----------------------------------
    mid_y = rotated.shape[0] // 2
    top_half = rotated[:mid_y, :]
    bottom_half = rotated[mid_y:, :]
    area_top = np.count_nonzero(top_half)
    area_bottom = np.count_nonzero(bottom_half)
    if area_bottom < area_top:
        rotated = cv2.rotate(rotated, cv2.ROTATE_180)
    # -----------------------------------
    # 2) Bow classes: enforce open RIGHT
    # -----------------------------------
    base_name = class_name.lower()
    if any(keyword in base_name for keyword in BOW_ALIGN_KEYWORDS):
        opens_right = bow_should_open_right(rotated)
        # we WANT right opening
        if opens_right is False:
            rotated = cv2.rotate(rotated, cv2.ROTATE_180)
    binary_rot = (rotated > 0).astype(np.uint8)
    coords_rot = np.column_stack(np.where(binary_rot > 0)).astype(np.float64)
    if coords_rot.shape[0] < 2:
        return None
    center_rot = coords_rot.mean(axis=0)
    coords_c = coords_rot - center_rot
    cov_rot = np.cov(coords_c.T)
    eigvals_rot, eigvecs_rot = np.linalg.eigh(cov_rot)
    length_major = float(4 * np.sqrt(max(eigvals_rot[1], 0)))
    overlay = None
    if return_overlay:
        overlay = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)
        if draw_overlay:
            contours, _ = cv2.findContours(binary_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                # draw contour
                cv2.drawContours(overlay, [largest], -1, (0, 255, 0), 1)
    return {"rotated": rotated, "maj": length_major, "overlay": overlay}
def combine_images_vertically(image_paths, out_path):
    imgs = [Image.open(p) for p in image_paths]
    max_width = max(im.width for im in imgs)
    total_height = sum(im.height for im in imgs)
    combined = Image.new("RGB", (max_width, total_height), (0, 0, 0))
    y = 0
    for im in imgs:
        combined.paste(im, (0, y))
        y += im.height
    combined.save(out_path)
# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root folder containing species subfolders")
    ap.add_argument("--outdir", default=None, help="Output directory (default: <root>/canvases)")
    ap.add_argument("--overlay", action="store_true", help="Draw overlay (contours/axes) on canvases")
    ap.add_argument("--max_row_width", type=int, default=6000)
    ap.add_argument("--margin", type=int, default=10)
    ap.add_argument("--row_spacing", type=int, default=20)
    ap.add_argument("--scale_bar_px", type=int, default=200)
    ap.add_argument("--scale_bar_text", default="0.2mm")
    ap.add_argument("--combine_vertical", action="store_true", help="Also create one combined vertical stack per species")
    args = ap.parse_args()
    ROOT = args.root
    OUTROOT = args.outdir or os.path.join(ROOT, "canvases")
    os.makedirs(OUTROOT, exist_ok=True)
    species_folders = sorted([
        d for d in os.listdir(ROOT)
        if d.startswith("@") and os.path.isdir(os.path.join(ROOT, d))
    ])
    for species in species_folders:
        species_dir = os.path.join(ROOT, species)
        class_folders = sorted([d for d in os.listdir(species_dir) if os.path.isdir(os.path.join(species_dir, d))])
        species_out = os.path.join(OUTROOT, species)
        os.makedirs(species_out, exist_ok=True)
        saved_class_pngs = []
        print(f"\n=== Species: {species} ===")
        for class_name in class_folders:
            class_dir = os.path.join(species_dir, class_name)
            out_png = os.path.join(species_out, f"{class_name}.png")
            print(f"  Canvas for class: {class_name}")
            items = []
            for fname in tqdm(sorted(os.listdir(class_dir)), desc=f"{species}/{class_name}", leave=False):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                    continue
                path = os.path.join(class_dir, fname)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                res = align_and_orient(
                    img, class_name,
                    return_overlay=args.overlay,
                    draw_overlay=args.overlay
                )
                if res is None:
                    continue
                base = res["overlay"] if (args.overlay and res["overlay"] is not None) else res["rotated"]
                cropped = tight_crop(base)
                items.append({
                    "img": cropped,
                    "maj": res["maj"],
                    "fname": fname
                })
            # sort by major axis (largest first)
            items.sort(key=lambda d: -d["maj"])
            # pack rows
            rows = []
            current = []
            current_w = args.margin
            for it in items:
                im = it["img"]
                h, w = im.shape[:2]
#                if current and (current_w + w + args.margin > (args.max_row_width - 600)):
                usable_width = args.max_row_width - RIGHT_PANEL_WIDTH
                if current and (current_w + w + args.margin > usable_width):
                    rows.append(current)
                    current = []
                    current_w = args.margin
                current.append({"img": im, "h": h, "w": w, **it})
                current_w += w + args.margin
            if current:
                rows.append(current)
            if not rows:
                print("    (no images)")
                continue
            # Compute real required canvas width
            canvas_w = args.max_row_width
            canvas_h = (
                sum(max(r["h"] for r in row) for row in rows)
                + args.row_spacing * (len(rows) + 1)
                + 80
            )
            canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
            font = cv2.FONT_HERSHEY_SIMPLEX
            y = args.row_spacing
            for row in rows:
                x = args.margin
                row_h = max(r["h"] for r in row)
                for r in row:
                    im = r["img"]
                    h, w = r["h"], r["w"]
                    y_off = row_h - h
                    if im.ndim == 2:
                        im_rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                    else:
                        im_rgb = im
                    canvas[y + y_off:y + y_off + h, x:x + w] = im_rgb
                    # optional label (sclerite_###)
                    m = re.search(r"sclerite_(\d+)", r["fname"])
                    if m and args.overlay:
                        number = m.group(1)
                        cv2.putText(canvas, number, (x + w//2, y + y_off - 5),
                                    font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    x += w + args.margin
                y += row_h + args.row_spacing
            # scale bar + class name
            bar_h = 5
            bar_margin = 100
            tick_h = 10
            text_size = 1.2
            thickness = 2
            bar_start_x = canvas_w - args.scale_bar_px - bar_margin - 150
            bar_end_x = canvas_w - bar_margin - 150
            bar_y = canvas_h - bar_margin
            cv2.rectangle(canvas, (bar_start_x, bar_y - bar_h), (bar_end_x, bar_y), (255, 255, 255), -1)
            cv2.line(canvas, (bar_start_x, bar_y - tick_h), (bar_start_x, bar_y + tick_h), (255, 255, 255), thickness)
            cv2.line(canvas, (bar_end_x, bar_y - tick_h), (bar_end_x, bar_y + tick_h), (255, 255, 255), thickness)
            (tw, th), _ = cv2.getTextSize(args.scale_bar_text, font, text_size, thickness)
            tx = bar_start_x + (args.scale_bar_px - tw) // 2
            ty = bar_y + tick_h + th + 5
            cv2.putText(canvas, args.scale_bar_text, (tx, ty), font, text_size, (255, 255, 255), thickness, cv2.LINE_AA)
            (cw, ch), _ = cv2.getTextSize(class_name, font, 1.5, 2)
            cx = bar_start_x + (args.scale_bar_px - cw) // 2
            cy = bar_y - bar_h - 30
            cv2.putText(canvas, class_name, (cx, cy), font, 1.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(out_png, canvas)
            saved_class_pngs.append(out_png)
            print(f"    ✅ wrote: {out_png}")
        if args.combine_vertical and saved_class_pngs:
            #out_combined = os.path.join(species_out, f"{species}_ALL_CLASSES.png")
            out_combined = os.path.join(ROOT, f"canvases", f"{species}_PLATE.png")
            # sort by numeric prefix if present
            saved_class_pngs = sorted(saved_class_pngs, key=lambda p: extract_number(os.path.basename(p)))
            combine_images_vertically(saved_class_pngs, out_combined)
            print(f"  ✅ wrote combined: {out_combined}")
if __name__ == "__main__":
    main()