#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# =========================================
# Extract_sclerite_features_excel
# v15 14.Mar.2026
# Author: Egger
# Extracts and statistically analyses  sclerite morphological features}.
# Images are aligned using principal component analysis to standardize orientation before calculating geometric descriptors (e.g., axis lengths, area, perimeter, circularity) and contour-based curvature metrics. 
# Texture features are derived from grayscale images using GLCM and entropy-based measures. 
# Feature datasets are compiled per species and sclerite class, and interspecific differences are evaluated using Kruskal–Wallis tests with FDR correction and pairwise effect-size estimates.},
# =========================================

import os
import re
import argparse
import warnings
import cv2
import numpy as np
import pandas as pd
import math
from tqdm import tqdm
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters.rank import entropy
from skimage.morphology import disk
from skimage.util import img_as_ubyte
from scipy.stats import entropy as shannon_entropy
from scipy.stats import kruskal
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    _HAS_SNS = True
except Exception:
    _HAS_SNS = False
# -----------------------------
# Helpers copied/adapted from your original script
# -----------------------------
BOW_ALIGN_KEYWORDS = {"collar", "hockey"}
def extract_texture_features(grayscale_img: np.ndarray):
    """Return (glcm_contrast, glcm_homogeneity, lbp_entropy, mean_entropy)."""
    image = img_as_ubyte(grayscale_img)
    try:
        glcm = graycomatrix(image, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
        contrast = float(graycoprops(glcm, "contrast")[0, 0])
        homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    except Exception:
        contrast = np.nan
        homogeneity = np.nan
    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    lbp_entropy = float(np.std(lbp))
    entropy_map = entropy(image, disk(3))
    mean_entropy = float(np.mean(entropy_map))
    return contrast, homogeneity, lbp_entropy, mean_entropy
def tight_crop(img: np.ndarray) -> np.ndarray:
    """Crop to non-zero bbox."""
    if img.ndim == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    coords = cv2.findNonZero((img_gray > 0).astype(np.uint8))
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    return img[y:y+h, x:x+w]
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
def align_and_orient(img: np.ndarray, class_name: str):
    """
    Align by PCA, enforce "heavy" mass below midline, then bow-open-right correction for certain classes.
    Returns dict with:
      rotated (uint8),
      major/minor lengths, length_ratio,
      area, perimeter, solidity, extent,
      plus derived features:
        perimeter_convex_ratio, convexity_loss,
        curvature_energy, max_curvature_norm, mean_curvature_norm,
        bend_asymmetry, curvature_symmetry,
        width_mean_rel, entropy_log_ratio, lap_log_ratio
    """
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
    # major/minor based on PCA eigenvalues
    length_major = float(4 * np.sqrt(max(eigvals_rot[1], 0)))
    length_minor = float(4 * np.sqrt(max(eigvals_rot[0], 0)))
    length_ratio = float(length_major / length_minor) if length_minor > 0 else 0.0
   # --- Long-axis area asymmetry ---
    cov_rot = np.cov(coords_c.T)
    eigvals_rot, eigvecs_rot = np.linalg.eigh(cov_rot)
    major_axis_vec = eigvecs_rot[:, np.argmax(eigvals_rot)]
    major_axis_vec = major_axis_vec / np.linalg.norm(major_axis_vec)
    # enforce consistent direction
    if major_axis_vec[0] < 0:
        major_axis_vec = -major_axis_vec
    # project centered coordinates
    projections = coords_c @ major_axis_vec
    area_lower = np.sum(projections > 0)
    area_upper = np.sum(projections < 0)
    total_area = area_lower + area_upper
    if total_area > 0:
        asymmetry_long_axis = (area_lower - area_upper) / total_area
    else:
        asymmetry_long_axis = np.nan
    # major/minor based on PCA eigenvalues
    # Note: eigvals order ascending
    length_major = float(4 * np.sqrt(max(eigvals_rot[1], 0)))
    length_minor = float(4 * np.sqrt(max(eigvals_rot[0], 0)))
    length_ratio = float(length_major / length_minor) if length_minor > 0 else 0.0
    area = float(np.sum(binary_rot))
    contours, _ = cv2.findContours(binary_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(largest, True))
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    hull_perimeter = float(cv2.arcLength(hull, True))
    solidity = float(area / hull_area) if hull_area > 0 else 0.0
    x, y, bw, bh = cv2.boundingRect(largest)
    bounding_area = float(bw * bh)
    extent = float(area / bounding_area) if bounding_area > 0 else 0.0
    perimeter_convex_ratio = float(perimeter / hull_perimeter) if hull_perimeter > 0 else np.nan
    convexity_loss = float((hull_perimeter - perimeter) / hull_perimeter) if hull_perimeter > 0 else np.nan
    # --- curvature / centerline-ish proxies (lightweight, similar spirit to your later versions) ---
    # Skeletonization not used; use contour turning angles as a proxy.
    pts = largest[:, 0, :].astype(np.float64)
    if pts.shape[0] < 10:
        curvature_energy = np.nan
        max_curv = np.nan
        mean_curv = np.nan
        bend_asym = np.nan
        curv_sym = np.nan
    else:
        # compute discrete curvature from successive direction changes
        v1 = np.diff(pts, axis=0)
        v2 = np.diff(pts, axis=0, prepend=pts[:1])
        # angles of segments
        ang = np.arctan2(v1[:, 1], v1[:, 0])
        dang = np.diff(np.unwrap(ang), prepend=ang[:1])
        curv = np.abs(dang)
        curvature_energy = float(np.nanmean(curv**2))
        max_curv = float(np.nanmax(curv)) if curv.size else np.nan
        mean_curv = float(np.nanmean(curv)) if curv.size else np.nan
        # normalize curvature by perimeter to reduce size effect
        denom = perimeter if perimeter > 0 else np.nan
        max_curv = float(max_curv / denom) if np.isfinite(denom) else np.nan
        mean_curv = float(mean_curv / denom) if np.isfinite(denom) else np.nan
        # bend asymmetry: split contour into halves and compare curvature energy
        mid = curv.size // 2
        e1 = float(np.nanmean(curv[:mid]**2)) if mid > 3 else np.nan
        e2 = float(np.nanmean(curv[mid:]**2)) if (curv.size - mid) > 3 else np.nan
        bend_asym = float((e1 - e2) / (e1 + e2)) if np.isfinite(e1) and np.isfinite(e2) and (e1 + e2) > 0 else np.nan
        # curvature symmetry: correlation between halves
        if mid > 5 and (curv.size - mid) > 5:
            a = curv[:mid]
            b = curv[-mid:][::-1]
            if np.std(a) > 0 and np.std(b) > 0:
                curv_sym = float(np.corrcoef(a, b)[0, 1])
            else:
                curv_sym = np.nan
        else:
            curv_sym = np.nan
    # width_mean_rel: mean width / major axis (rough)
    # use bounding box width after alignment as proxy
    width_mean_rel = float(bw / length_major) if length_major > 0 else np.nan
    # entropy_log_ratio + lap_log_ratio: simple texture ratios on aligned binary-filled image
    # Use entropy of grayscale rotated (not just binary) for stability:
    rot_u8 = rotated.astype(np.uint8)
    # local entropy mean (already computed in extract_texture_features; but we also provide a ratio here)
    ent_map = entropy(img_as_ubyte(rot_u8), disk(3))
    ent_mean = float(np.mean(ent_map)) if ent_map is not None else np.nan
    # "log" (LoG) response via Laplacian of Gaussian proxy: Laplacian on blurred image
    blur = cv2.GaussianBlur(rot_u8, (0, 0), 1.0)
    lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=3)
    lap_abs_mean = float(np.mean(np.abs(lap)))
    # Create ratios (log-scale to reduce dynamic range)
    # Add eps to avoid log(0)
    eps = 1e-9
    entropy_log_ratio = float(np.log(ent_mean + eps) / np.log((area + 1.0) + eps)) if area > 0 else np.nan
    lap_log_ratio = float(np.log(lap_abs_mean + eps) / np.log((perimeter + 1.0) + eps)) if perimeter > 0 else np.nan
    return {
        "rotated": rotated,
        "primary_axis": length_major / 1000,
        "secondary_axis": length_minor / 1000,
        "length_ratio": length_ratio,
        "asymmetry_long_axis": asymmetry_long_axis,
        "area": area / 1000000,
        "perimeter": perimeter / 1000,
        "solidity": solidity,
        "extent": extent,
        "perimeter_convex_ratio": perimeter_convex_ratio,
        "convexity_loss": convexity_loss,
        "curvature_energy": curvature_energy,
        "max_curvature_norm": max_curv,
        "mean_curvature_norm": mean_curv,
        "bend_asymmetry": bend_asym,
        "curvature_symmetry": curv_sym,
        "width_mean_rel": width_mean_rel,
        "entropy_log_ratio": entropy_log_ratio,
        "lap_log_ratio": lap_log_ratio,
    }
def significance_stars(p):
    if pd.isnull(p): return ""
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return ""
def kw_heatmap(kruskal_df: pd.DataFrame, out_png: str):
    """Make annotated -log10(p) heatmap. Uses seaborn if available, else matplotlib."""
    heatmap_data = kruskal_df.pivot(index="feature", columns="sclerite_class", values="p_value")
    def extract_numeric_prefix(col):
        try:
            return int(str(col).split("-")[0])
        except Exception:
            return 10**9
    sorted_columns = sorted(heatmap_data.columns, key=extract_numeric_prefix)
    heatmap_data = heatmap_data[sorted_columns]
    log_p = -np.log10(heatmap_data)
    log_p = log_p.replace([np.inf, -np.inf], np.nan)
    # annotations: "p\n***"
    annot = heatmap_data.copy()
    for col in annot.columns:
        annot[col] = annot[col].map(lambda p: "" if pd.isnull(p) else f"{p:.2g}\n{significance_stars(p)}")
    annot_matrix = annot.values
    plt.figure(figsize=(18, 8))
    if _HAS_SNS:
        from matplotlib.colors import LinearSegmentedColormap
        colors = ["white", "yellow", "orange", "red"]
        positions = [0, 1.3/3, 2.0/3, 1.0]
        cmap = LinearSegmentedColormap.from_list("wyor", list(zip(positions, colors)))
        sns.heatmap(
            log_p,
            annot=annot_matrix,
            fmt="",
            cmap=cmap,
            mask=heatmap_data.isnull(),
            cbar_kws={"label": r"$-\log_{10}$(p-value)"},
            linewidths=0.5,
            linecolor="gray",
            vmin=0,
            vmax=3,
            center=1.7,
            annot_kws={"size": 9, "color": "black", "ha": "center", "va": "center", "family": "monospace"},
        )
    else:
        im = plt.imshow(log_p.values, aspect="auto")
        plt.colorbar(im, label=r"$-\log_{10}$(p-value)")
        # write text
        for i in range(log_p.shape[0]):
            for j in range(log_p.shape[1]):
                plt.text(j, i, annot_matrix[i, j], ha="center", va="center", fontsize=7)
        plt.xticks(range(log_p.shape[1]), log_p.columns, rotation=45, ha="right")
        plt.yticks(range(log_p.shape[0]), log_p.index)
    plt.title("Kruskal–Wallis p-values by Feature and Sclerite Class")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
def analyze_feature_correlations(df: pd.DataFrame, outdir: str,
                                 threshold: float = 0.9):
    """
    Compute and print absolute Pearson correlations between features.
    Save full matrix and sorted feature-pair list.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove obvious non-features if desired
    exclude = {"dummy_random_uniform"}
    feature_cols = [c for c in numeric_cols if c not in exclude]
    print("\n=== Correlation Analysis (Pearson) ===")
    print(f"Number of numeric features: {len(feature_cols)}")
    corr = df[feature_cols].corr(method="pearson")
    abs_corr = corr.abs()
    # Save full matrix
    corr_csv = os.path.join(outdir, "feature_correlation_matrix.csv")
    abs_corr.to_csv(corr_csv)
    print(f"📊 Saved full |r| matrix to: {corr_csv}")
    # Extract upper triangle pairs
    pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            f1 = feature_cols[i]
            f2 = feature_cols[j]
            r = abs_corr.loc[f1, f2]
            pairs.append((f1, f2, r))
    # Sort by |r| descending
    pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)
    # Save sorted list
    pairs_df = pd.DataFrame(pairs_sorted, columns=["feature_1", "feature_2", "|r|"])
    pairs_csv = os.path.join(outdir, "feature_correlation_pairs_sorted.csv")
    pairs_df.to_csv(pairs_csv, index=False)
    print(f"📊 Saved sorted |r| pairs to: {pairs_csv}")
    print("\nTop correlated feature pairs:")
    for f1, f2, r in pairs_sorted[:20]:
        print(f"{f1:25s}  vs  {f2:25s}  |r| = {r:.4f}")

    print("\nStrong correlations (|r| >= {:.2f}):".format(threshold))
    for f1, f2, r in pairs_sorted:
        if r >= threshold:
            print(f"{f1:25s}  vs  {f2:25s}  |r| = {r:.4f}")
    print("=== End Correlation Analysis ===\n")
def compute_pairwise_cohens_d(df: pd.DataFrame,
                              features: list,
                              min_n: int = 3):
    """
    Compute pairwise Cohen's d per (class, feature, species pair).
    Returns dataframe.
    """
    results = []
    classes = sorted(df["class"].unique())
    species_list = sorted(df["species"].unique())
    for sclerite_class in classes:
        subset = df[df["class"] == sclerite_class]
        for feature in features:
            if feature not in subset.columns:
                continue
            # collect data per species
            species_data = {}
            for sp in species_list:
                vals = subset[subset["species"] == sp][feature].dropna()
                if len(vals) >= min_n:
                    species_data[sp] = vals
            valid_species = sorted(species_data.keys())
            # pairwise combinations
            for i in range(len(valid_species)):
                for j in range(i+1, len(valid_species)):
                    sp1 = valid_species[i]
                    sp2 = valid_species[j]
                    x1 = species_data[sp1]
                    x2 = species_data[sp2]
                    n1 = len(x1)
                    n2 = len(x2)
                    mean1 = np.mean(x1)
                    mean2 = np.mean(x2)
                    var1 = np.var(x1, ddof=1)
                    var2 = np.var(x2, ddof=1)
                    pooled_sd = np.sqrt(
                        ((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2)
                    ) if (n1+n2-2) > 0 else np.nan
                    if pooled_sd and pooled_sd > 0:
                        d = (mean1 - mean2) / pooled_sd
                    else:
                        d = np.nan
                    results.append({
                        "sclerite_class": sclerite_class,
                        "feature": feature,
                        "species_1": sp1,
                        "species_2": sp2,
                        "n1": n1,
                        "n2": n2,
                        "mean1": mean1,
                        "mean2": mean2,
                        "cohens_d": d,
                        "abs_cohens_d": abs(d) if np.isfinite(d) else np.nan
                    })
    return pd.DataFrame(results)  
# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root folder containing species subfolders")
    ap.add_argument("--outdir", default=None, help="Output directory (default: --root)")
    ap.add_argument("--overlay", action="store_true", help="(Unused here) kept for compatibility")
    ap.add_argument("--kw", action="store_true", help="Run Kruskal–Wallis per class/feature + annotated heatmap")
    ap.add_argument("--seed", type=int, default=42, help="Seed for dummy feature")
    args = ap.parse_args()
    ROOT = args.root
    OUTDIR = args.outdir or ROOT
    os.makedirs(OUTDIR, exist_ok=True)
    species_folders = [d for d in os.listdir(ROOT) if d.startswith("@") and os.path.isdir(os.path.join(ROOT, d))]
    species_folders = sorted(species_folders)
    all_species_stats = []
    for species in species_folders:
        species_dir = os.path.join(ROOT, species)
        class_folders = [d for d in os.listdir(species_dir) if os.path.isdir(os.path.join(species_dir, d))]
        class_folders = sorted(class_folders)
        rows = []
        print(f"\n=== Species: {species} ===")
        for class_name in class_folders:
            class_dir = os.path.join(species_dir, class_name)
            print(f"  Processing class: {class_name}")
            for fname in tqdm(sorted(os.listdir(class_dir)), desc=f"{species}/{class_name}", leave=False):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                    continue
                path = os.path.join(class_dir, fname)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                feat = align_and_orient(img, class_name)
                if feat is None:
                    continue
                aligned = feat["rotated"]
                contrast, homogeneity, lbp_ent, mean_ent = extract_texture_features(aligned)
                perimeter = feat["perimeter"]
                area = feat["area"]
                perimeter_area_ratio = float(perimeter / area) if area > 0 else np.nan
                circularity = float(4 * math.pi * area / (perimeter ** 2)) if perimeter > 0 else np.nan
                clean_features = {
                    "primary_axis": feat["primary_axis"],
                    "secondary_axis": feat["secondary_axis"],
                    "perimeter": feat["perimeter"],
                    "area": feat["area"],
                    "length_ratio": feat["length_ratio"],
                    "perimeter_area_ratio": perimeter_area_ratio,
                    "circularity": circularity,
                    "perimeter_convex_ratio": feat["perimeter_convex_ratio"],
                    "solidity": feat["solidity"],
                    "mean_curvature_norm": feat["mean_curvature_norm"],
                    "convexity_loss": feat["convexity_loss"],
                    "asymmetry_long_axis": feat["asymmetry_long_axis"],
                    "bend_asymmetry": feat["bend_asymmetry"],
                    "curvature_symmetry": feat["curvature_symmetry"],
                    "entropy": mean_ent,
                    "lap_log_ratio": feat["lap_log_ratio"],
                }
                row = {
                    "species": species,
                    "class": class_name,
                    "filename": fname,
                    **clean_features,
                }
                rows.append(row)
        df = pd.DataFrame(rows)
        if df.empty:
            print(f"  WARNING: no data extracted for species={species}")
            continue
        # dummy feature (global per-species)
        rng = np.random.default_rng(args.seed)
        df["dummy_random_uniform"] = rng.uniform(-1.0, 1.0, size=len(df))
        # write per-species
        out_stats_csv = os.path.join(OUTDIR, f"{species}_sclerite_shape_statistics.csv")
        df.to_csv(out_stats_csv, index=False)
        print(f"  📊 wrote: {out_stats_csv}")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        summary = df.groupby("class")[numeric_cols].agg(["median", "mean", "min", "max", "std"])
        out_summary_csv = os.path.join(OUTDIR, f"{species}_sclerite_summary_statistics.csv")
        summary.to_csv(out_summary_csv)
        print(f"  📊 wrote: {out_summary_csv}")
        all_species_stats.append(df)
    if not all_species_stats:
        raise SystemExit("No species data extracted. Check folder structure and images.")
    combined_df = pd.concat(all_species_stats, ignore_index=True)
#    analyze_feature_correlations(combined_df, OUTDIR, threshold=0.9)
    # Excel export (core artifact used downstream)
    excel_path = os.path.join(OUTDIR, "all_species_sclerite_stats.xlsx")
    with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
        for df_sp in all_species_stats:
            sp = str(df_sp["species"].iloc[0])
            df_sp.to_excel(writer, sheet_name=sp[:31], index=False)
            numeric_cols = df_sp.select_dtypes(include=[np.number]).columns
            summary = df_sp.groupby("class")[numeric_cols].agg(["median", "mean", "min", "max", "std"])
            summary.to_excel(writer, sheet_name=(sp[:27] + "_summary")[:31])
        # optionally: KW sheet
        if args.kw:
            from statsmodels.stats.multitest import multipletests
            numeric_cols = combined_df.select_dtypes(include=[np.number]).columns.tolist()
            exclude = {"dummy_random_uniform"}
            features_to_test = [c for c in numeric_cols if c not in exclude]
            kruskal_results = []
            classes = sorted(combined_df["class"].unique())
            species_list = sorted(combined_df["species"].unique())
            for sclerite_class in classes:
                subset = combined_df[combined_df["class"] == sclerite_class]
                for feature in features_to_test:
                    groups = []
                    n_total = 0
                    for sp in species_list:
                        vals = subset[subset["species"] == sp][feature].dropna()
                        if len(vals) >= 3:   # require minimum n per species
                            groups.append(vals)
                            n_total += len(vals)
                    k = len(groups)
                    if k >= 2:
                        try:
                            H, p = kruskal(*groups)
                        except Exception:
                            H, p = np.nan, np.nan
                    else:
                        H, p = np.nan, np.nan
                    # Effect size (eta squared)
                    if np.isfinite(H) and k > 1 and n_total > k:
                        eta2 = (H - k + 1) / (n_total - k)
                        eta2 = max(0.0, eta2)
                    else:
                        eta2 = np.nan
                    kruskal_results.append({
                        "sclerite_class": sclerite_class,
                        "feature": feature,
                        "n_species_with_data": k,
                        "n_total_observations": n_total,
                        "H_statistic": H,
                        "p_value_raw": p,
                        "eta_squared": eta2,
                    })
            kw_df = pd.DataFrame(kruskal_results)
            # ------------------------
            # FDR correction per class
            # ------------------------
            kw_df["p_value_fdr"] = np.nan
            for cls in kw_df["sclerite_class"].unique():
                mask = kw_df["sclerite_class"] == cls
                pvals = kw_df.loc[mask, "p_value_raw"]
                valid_mask = pvals.notna()
                if valid_mask.sum() > 0:
                    _, pvals_corr, _, _ = multipletests(
                        pvals[valid_mask],
                        method="fdr_bh"
                    )
                    # Proper single-step assignment
                    kw_df.loc[mask & valid_mask, "p_value_fdr"] = pvals_corr   
            # Significance stars
            def stars(p):
                if pd.isnull(p): return ""
                if p < 0.001: return "***"
                if p < 0.01: return "**"
                if p < 0.05: return "*"
                return ""
            kw_df["significance_raw"] = kw_df["p_value_raw"].apply(stars)
            kw_df["significance_fdr"] = kw_df["p_value_fdr"].apply(stars)
            # Sort nicely
            kw_df = kw_df.sort_values(["sclerite_class", "eta_squared"], ascending=[True, False])
            kw_df.to_excel(writer, sheet_name="Kruskal_Wallis", index=False)
            # ------------------------------------
            # Pairwise Cohen's d
            # ------------------------------------
            features_for_d = features_to_test  # same features used in KW
            d_df = compute_pairwise_cohens_d(
                combined_df,
                features_for_d,
                min_n=3
            )
            d_df = d_df.sort_values(
                ["sclerite_class", "abs_cohens_d"],
                ascending=[True, False]
            )
            d_df.to_excel(writer, sheet_name="Cohens_d_Pairwise", index=False)
    print(f"\n✅ wrote Excel: {excel_path}")
    # KW artifacts (csv + heatmap) outside excel if requested
    if args.kw:
        kw_csv = os.path.join(OUTDIR, "kruskal_wallis_results.csv")
        kw_df.to_csv(kw_csv, index=False)
        print(f"✅ wrote: {kw_csv}")
#        kw_png = os.path.join(OUTDIR, "kruskal_pval_heatmap.png")
#        kw_heatmap(kw_df, kw_png)
#        print(f"✅ wrote: {kw_png}")
if __name__ == "__main__":
    main()