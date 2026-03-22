# =========================================
# Normalize_images_to_scale
# v2 23.Feb.2026
# Author: Egger
# normalises the scale and calibrates the images}.
# The spatial scale of microscopy images is standardized by resampling them to a defined target pixel size (µm per pixel). 
# It ensures that all images within a dataset share the same physical scale, enabling consistent quantitative analysis of morphological features.}
# =========================================


from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
try:
    import tifffile
except ImportError:
    tifffile = None
# -------------------------
# Scale helpers
# -------------------------
def _ratio_to_float(val) -> float | None:
    """
    TIFF XResolution/YResolution can appear as:
      - (num, den)
      - fractions.Fraction
      - float/int
    """
    if val is None:
        return None
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        den = den if den != 0 else 1
        return float(num) / float(den)
    try:
        return float(val)
    except Exception:
        return None
def read_um_per_px_from_tiff_metadata(img_path: Path) -> float | None:
    """
    Reads um/px from TIFF tags:
      - XResolution, ResolutionUnit
    ResolutionUnit: 2=inches, 3=centimeters
    Returns um_per_px or None if unavailable.
    """
    if tifffile is None:
        return None
    if img_path.suffix.lower() not in (".tif", ".tiff"):
        return None
    try:
        with tifffile.TiffFile(str(img_path)) as tif:
            page = tif.pages[0]
            tags = page.tags
            xres_tag = tags.get("XResolution", None)
            unit_tag = tags.get("ResolutionUnit", None)
            if xres_tag is None or unit_tag is None:
                return None
            xres = _ratio_to_float(xres_tag.value)
            unit = int(unit_tag.value)
            if xres is None or xres <= 0:
                return None
            # xres is pixels per unit
            if unit == 2:  # inch
                px_per_inch = xres
                um_per_px = 25400.0 / px_per_inch  # 25.4 mm = 25400 µm
                return um_per_px
            elif unit == 3:  # cm
                px_per_cm = xres
                um_per_px = 10000.0 / px_per_cm  # 1 cm = 10000 µm
                return um_per_px
            else:
                return None
    except Exception:
        return None
def px_per_cm_from_um_per_px(um_per_px: float) -> float:
    # um_per_px = 10000 / (px_per_cm)
    return 10000.0 / float(um_per_px)
def close_enough(a: float, b: float, rel_tol: float = 0.01) -> bool:
    """Relative tolerance comparison (default 1%)."""
    if a == 0 or b == 0:
        return False
    return abs(a - b) / max(abs(a), abs(b)) <= rel_tol
# -------------------------
# Image IO / resampling
# -------------------------
PIL_RESAMPLE = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
def load_image_pil(img_path: Path, grayscale: bool) -> Image.Image:
    im = Image.open(img_path)
    if grayscale:
        if im.mode != "L":
            im = im.convert("L")
    else:
        # keep as-is; but ensure a sane mode
        if im.mode not in ("L", "RGB"):
            im = im.convert("RGB")
    return im
def resample_to_target_scale(
    im: Image.Image,
    current_um_per_px: float,
    target_um_per_px: float,
    resample: str,
) -> Image.Image:
    """
    If current_um_per_px != target_um_per_px:
      factor = current / target
      new_px = old_px * factor
    Example:
      current=2.0 um/px, target=1.0 um/px => factor=2 => upsample (more pixels)
      current=1.0 um/px, target=2.0 um/px => factor=0.5 => downsample
    """
    factor = float(current_um_per_px) / float(target_um_per_px)
    w, h = im.size
    new_w = max(1, int(round(w * factor)))
    new_h = max(1, int(round(h * factor)))
    if new_w == w and new_h == h:
        return im
    return im.resize((new_w, new_h), resample=PIL_RESAMPLE[resample])
def write_tiff_with_scale(
    out_path: Path,
    im: Image.Image,
    target_um_per_px: float,
    compression: str = "deflate",
    keep_description_from: Path | None = None,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    px_per_cm = px_per_cm_from_um_per_px(target_um_per_px)
    # Description handling (best-effort)
    description = None
    if keep_description_from is not None and tifffile is not None and keep_description_from.suffix.lower() in (".tif", ".tiff"):
        try:
            with tifffile.TiffFile(str(keep_description_from)) as tif:
                desc = tif.pages[0].description
                if desc:
                    description = str(desc)
        except Exception:
            description = None
    # Append normalization note
    note = f"NormalizedScale: {target_um_per_px:.8f} um_per_px (ResolutionUnit=CENTIMETER)"
    if description:
        if note not in description:
            description = description.rstrip() + "\n" + note
    else:
        description = note
    # Write using tifffile if available (more reliable for tags)
    arr = np.array(im)
    if arr.dtype != np.uint8:
        # SEM should be 8-bit; ensure consistent outputs
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if tifffile is not None:
        # resolution in tifffile is (xres, yres) in "resolutionunit"
        # resolutionunit can be "CENTIMETER"
        photometric = "minisblack" if (arr.ndim == 2) else "rgb"
        tifffile.imwrite(
            str(out_path),
            arr,
            photometric=photometric,
            compression=compression,
            resolution=(px_per_cm, px_per_cm),
            resolutionunit="CENTIMETER",
            description=description,
        )
    else:
        # Fallback: PIL writing (scale tags may be less robust across software)
        # Use cm: unit=3
        from PIL import TiffImagePlugin
        tiffinfo = TiffImagePlugin.ImageFileDirectory_v2()
        tiffinfo[TiffImagePlugin.X_RESOLUTION] = (int(round(px_per_cm)), 1)
        tiffinfo[TiffImagePlugin.Y_RESOLUTION] = (int(round(px_per_cm)), 1)
        tiffinfo[TiffImagePlugin.RESOLUTION_UNIT] = 3
        im.save(str(out_path), format="TIFF", compression="tiff_deflate", tiffinfo=tiffinfo)
# -------------------------
# Main
# -------------------------
def list_images(root: Path, exts: tuple[str, ...]) -> list[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts])
def main():
    ap = argparse.ArgumentParser(description="Normalize image scale by resampling to a target um/px and writing TIFF scale metadata.")
    ap.add_argument("--input_root", required=True, type=str, help="Input folder (recursively scanned).")
    ap.add_argument("--output_root", required=True, type=str, help="Output folder (structure preserved).")
    ap.add_argument("--target_um_per_px", type=float, default=(100.0/70.0),
                    help="Target scale in um/px. Default: 100/70 = 1.428571...")
    ap.add_argument("--origin_um_per_px", type=float, default=None,
                    help="Fallback scale (um/px) if input has no readable metadata (required for PNG/JPG or metadata-less TIFF).")
    ap.add_argument("--grayscale", action="store_true", help="Convert images to 8-bit grayscale.")
    ap.add_argument("--resample", type=str, default="lanczos", choices=list(PIL_RESAMPLE.keys()),
                    help="Resampling filter used when resizing.")
    ap.add_argument("--tol", type=float, default=0.01, help="Relative tolerance for 'already at target' (default 0.01 = 1%).")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    ap.add_argument("--exts", type=str, default=".png,.jpg,.jpeg,.bmp,.tif,.tiff",
                    help="Comma-separated extensions to include.")
    ap.add_argument("--force", action="store_true", help="Rescale in any case."),
    args = ap.parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    exts = tuple(e.strip().lower() for e in args.exts.split(",") if e.strip())
    files = list_images(input_root, exts)
    if len(files) == 0:
        raise SystemExit(f"No images found under {input_root} with extensions {exts}")
    # If any non-TIFF is present, origin_um_per_px is effectively required
    if args.origin_um_per_px is None:
        has_non_tiff = any(p.suffix.lower() not in (".tif", ".tiff") for p in files)
        if has_non_tiff:
            raise SystemExit("origin_um_per_px is required when input includes non-TIFF files (png/jpg/etc) without scale metadata.")
    print(f"Found {len(files)} images under: {input_root}")
    print(f"Target scale: {args.target_um_per_px:.8f} um/px")
    if args.origin_um_per_px is not None:
        print(f"Fallback origin scale: {args.origin_um_per_px:.8f} um/px")
    n_resampled = 0
    n_kept = 0
    n_fallback = 0
    for src in tqdm(files, desc="Normalizing"):
        rel = src.relative_to(input_root)
        #dst = output_root / rel.with_suffix(".tif")
        dst = output_root / rel.with_name(rel.stem + "-cal.tif")
        if dst.exists() and not args.overwrite:
            continue
        # Determine current scale
        current_um_per_px = read_um_per_px_from_tiff_metadata(src)
        if args.force is not None or current_um_per_px is None:
            if args.origin_um_per_px is None:
                raise SystemExit(f"No scale metadata in {src} and --origin_um_per_px not provided.")
            current_um_per_px = float(args.origin_um_per_px)
            n_fallback += 1
        im = load_image_pil(src, grayscale=args.grayscale)
        # Resample if scale differs
        if args.force is None or close_enough(current_um_per_px, args.target_um_per_px, rel_tol=args.tol):
            im2 = im
            n_kept += 1
        else:
            im2 = resample_to_target_scale(
                im,
                current_um_per_px=current_um_per_px,
                target_um_per_px=args.target_um_per_px,
                resample=args.resample,
            )
            n_resampled += 1
        # Preserve description if input is TIFF (best effort)
        keep_desc = src if src.suffix.lower() in (".tif", ".tiff") else None
        write_tiff_with_scale(
            out_path=dst,
            im=im2,
            target_um_per_px=args.target_um_per_px,
            compression="deflate",
            keep_description_from=keep_desc,
        )
    print("\nDone.")
    print(f"Output: {output_root.resolve()}")
    print(f"Kept (already at target): {n_kept}")
    print(f"Resampled: {n_resampled}")
    print(f"Used fallback origin scale: {n_fallback}")
    if tifffile is None:
        print("\nNOTE: 'tifffile' not installed; used PIL fallback for TIFF tags. "
              "Install tifffile for more robust metadata handling:\n  pip install tifffile")
if __name__ == "__main__":
    main()
