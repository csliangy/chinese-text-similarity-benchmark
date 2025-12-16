"""
evaluation_master.py
Full evaluation pipeline:
 - Build NxN similarity matrices
 - Z-score heatmaps
 - Within-vs-between effect-size analysis
 - Dual-axis Δ + d bar charts
 - Δ–d scatter plots
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from scipy.stats import combine_pvalues


import config_eval as cfg

os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def extract_index(s):
    m = re.findall(r"\d+", str(s))
    return int(m[-1]) if m else None

def build_index_map(df):
    names = pd.unique(pd.concat([df["file1"], df["file2"]], ignore_index=True))
    idxs = [extract_index(x) for x in names]

    # Case 1: files already have numeric endings (preferred)
    if all(i is not None for i in idxs):
        mapping = {name: extract_index(name) for name in names}
        return mapping, max(mapping.values())

    # Case 2: fallback: alphabetical sort
    names_sorted = sorted(names)
    mapping = {name: i + 1 for i, name in enumerate(names_sorted)}
    return mapping, len(names_sorted)

def build_matrix(df, metric, name_to_idx, n):
    M = np.zeros((n, n), dtype=float)
    for _, r in df.iterrows():
        i = name_to_idx[r["file1"]] - 1
        j = name_to_idx[r["file2"]] - 1
        v = float(r[metric])
        M[i, j] = v
        M[j, i] = v
    np.fill_diagonal(M, 1.0)
    return M

def upper_triangle(mat):
    return mat[np.triu_indices_from(mat, k=1)]

def ranges_to_mask(n, ranges):
    mask = np.zeros((n, n), dtype=bool)
    for a, b in ranges:
        for i in range(a, b + 1):
            for j in range(a, b + 1):
                if i != j:
                    mask[i - 1, j - 1] = True
    return mask

def cohen_d(within, between):
    m1, m2 = within.mean(), between.mean()
    s1, s2 = within.std(ddof=1), between.std(ddof=1)
    n1, n2 = len(within), len(between)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / max(n1 + n2 - 2, 1))
    return (m1 - m2) / sp if sp > 0 else 0.0

def mannwhitney_p(within, between):
    """
    Non-parametric significance test for within vs between similarity.
    Returns two-sided p-value.
    """
    if len(within) < 2 or len(between) < 2:
        return np.nan
    try:
        _, p = mannwhitneyu(within, between, alternative="two-sided")
        return float(p)
    except Exception:
        return np.nan

# -------------------------------------------------------
# Z-score normalization
# -------------------------------------------------------
def zscore_norm(mat):
    vals = upper_triangle(mat)
    mu, sigma = vals.mean(), vals.std()
    if sigma <= 0:
        Z = np.zeros_like(mat)
        np.fill_diagonal(Z, 0)
        return Z, float(mu), float(sigma)
    Z = (mat - mu) / sigma
    np.fill_diagonal(Z, 0)
    return Z, float(mu), float(sigma)

# -------------------------------------------------------
# Heatmap plotter
# -------------------------------------------------------
def plot_heatmap(matrix, title, outfile):
    n = matrix.shape[0]
    plt.figure(figsize=(6.8, 5.6))

    im = plt.imshow(
        matrix,
        origin="lower",
        cmap="viridis",
        aspect="equal",
        extent=[1, n, 1, n],
    )
    #plt.colorbar(im, label="Z-score similarity")

    #plt.title(title, fontsize=11)
    #plt.xlabel("Text index")
    #plt.ylabel("Text index")

    ticks = list(range(1, n + 1))
    if n > 20:
        step = max(1, n // 10)
        ticks = list(range(1, n + 1, step))

    plt.xticks(ticks)
    plt.yticks(ticks)

    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()

# -------------------------------------------------------
# Dual-axis bar charts (for aggregated Δ & d)
# -------------------------------------------------------
def plot_dual_axis_bar(agg_df, outdir):
    os.makedirs(outdir, exist_ok=True)

    pretty = {
        "tfidf_cosine": "TF–IDF",
        "bm25_norm": "BM25",
        "sbert_cosine": "SBERT",
        "simcse_cosine": "SimCSE",
        "sbert_bm25_hybrid": "SBERT+BM25",
        "simcse_bm25_hybrid": "SimCSE+BM25",
    }

    order = list(pretty.keys())

    colors1 = "#1f77b4"  # Delta
    colors2 = "#d62728"  # Cohen's d

    for rel in agg_df["relation"].unique():
        sub = agg_df[agg_df["relation"] == rel].set_index("metric")
        sub = sub.loc[order]  # fixed algorithm ordering

        metrics = [pretty[m] for m in order]
        delta = sub["delta_within_minus_between"].values
        dvals = sub["cohens_d"].values

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax1 = plt.subplots(figsize=(8.2, 5.2))

        ax1.bar(x - width/2, delta, width, color=colors1, label="Δ (mean separation)")
        ax1.set_ylabel("Δ (Within−Between)", color=colors1, fontsize=12)
        ax1.tick_params(axis='y', labelcolor=colors1)

        ax2 = ax1.twinx()
        ax2.bar(x + width/2, dvals, width, color=colors2, label="Cohen's d")
        ax2.set_ylabel("Cohen’s d (Effect Size)", color=colors2, fontsize=12)
        ax2.tick_params(axis='y', labelcolor=colors2)

        plt.xticks(x, metrics, rotation=25, ha="right")
        plt.title(f"Δ and Cohen’s d — {rel.replace('_',' ').title()}", fontsize=13)

        fig.tight_layout()
        out_path = os.path.join(outdir, f"dual_axis_{rel}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[Saved] {out_path}")

# -------------------------------------------------------
# Scatter plot (Δ vs d)
# -------------------------------------------------------
def plot_scatter_delta_d(summary_agg, outdir):
    os.makedirs(outdir, exist_ok=True)

    pretty = {
        "tfidf_cosine": "TF–IDF",
        "bm25_norm": "BM25",
        "sbert_cosine": "SBERT",
        "simcse_cosine": "SimCSE",
        "sbert_bm25_hybrid": "SBERT+BM25",
        "simcse_bm25_hybrid": "SimCSE+BM25",
    }

    colors = {
        "tfidf_cosine": "#1f77b4",
        "bm25_norm": "#ff7f0e",
        "sbert_cosine": "#2ca02c",
        "simcse_cosine": "#d62728",
        "sbert_bm25_hybrid": "#9467bd",
        "simcse_bm25_hybrid": "#8c564b",
    }

    for rel in summary_agg["relation"].unique():
        sub = summary_agg[summary_agg["relation"] == rel]

        fig, ax = plt.subplots(figsize=(7.0, 6.0))
        ax.grid(alpha=0.3)

        x_vals = sub["delta_within_minus_between"].values
        y_vals = sub["cohens_d"].values

        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)

        pad_x = 0.08 * (x_max - x_min)
        pad_y = 0.12 * (y_max - y_min)  # little extra for label-top space

        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)

        # Label vertical offset (data space)
        dy = 0.02 * (y_max - y_min)

        for _, row in sub.iterrows():
            x = row["delta_within_minus_between"]
            y = row["cohens_d"]
            metric = row["metric"]
            label = pretty[metric]

            # scatter point
            ax.scatter(
                x, y,
                s=140,
                color=colors[metric],
                edgecolors="black",
                linewidth=1.1,
                zorder=3,
            )

            # ---- LABEL DIRECTLY ABOVE DOT ----
            ax.text(
                x, y + dy,
                label,
                fontsize=9,
                ha="center",
                va="bottom",
                zorder=4,
                clip_on=True,
            )

        ax.set_xlabel("Δ (Within–Between Mean Difference)", fontsize=12)
        ax.set_ylabel("Cohen’s d (Effect Size)", fontsize=12)
        ax.set_title(
            f"Δ vs. Cohen’s d — {rel.replace('_',' ').title()}",
            fontsize=13
        )

        plt.tight_layout()
        out_path = os.path.join(outdir, f"scatter_delta_d_{rel}.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"[Saved] {out_path}")

# -------------------------------------------------------
# Main
# -------------------------------------------------------
summary_rows = []

for dataset in cfg.DATASETS:
    if not os.path.exists(dataset):
        print(f"[WARN] Missing file: {dataset} — skipped")
        continue

    df = pd.read_csv(dataset)
    if not {"file1", "file2"}.issubset(df.columns):
        raise ValueError(f"{dataset} missing required columns")

    name_to_idx, n = build_index_map(df)
    rel_masks = {r: ranges_to_mask(n, cfg.RELATIONS[r]) for r in cfg.RELATIONS}
    tri = np.triu_indices(n, k=1)

    dataset_base = os.path.splitext(os.path.basename(dataset))[0]

    for metric in cfg.METRICS:
        if metric not in df.columns:
            continue

        M = build_matrix(df, metric, name_to_idx, n)
        Z, mu, sigma = zscore_norm(M)

        # Heatmap
        heat_out = os.path.join(cfg.OUTPUT_DIR, f"heatmap_z_{metric}_{dataset_base}.png")
        plot_heatmap(Z, f"{metric} — {dataset_base}", heat_out)

        sims = M[tri]

        # Per-relation statistics
        for rel, mask in rel_masks.items():
            y = mask[tri].astype(int)
            within = sims[y == 1]
            between = sims[y == 0]

            row = {
                "dataset": dataset_base,
                "metric": metric,
                "relation": rel,
                "mean_within": round(within.mean(), 3),
                "mean_between": round(between.mean(), 3),
                "delta_within_minus_between": round(within.mean() - between.mean(), 3),
                "cohens_d": round(cohen_d(within, between), 2),
                "p_value": mannwhitney_p(within, between),   # ✅ NEW
                "z_mu": round(mu, 3),
                "z_sigma": round(sigma, 3),
                "n_texts": n,
            }

            summary_rows.append(row)

# Save full summary
summary_df = pd.DataFrame(summary_rows)
path_all = os.path.join(cfg.OUTPUT_DIR, "summary_relations_all_datasets.csv")
summary_df.to_csv(path_all, index=False, encoding="utf-8-sig")
print(f"[Saved] {path_all}")

# Aggregate mean summary
if not summary_df.empty:
    agg = summary_df.groupby(["relation", "metric"], as_index=False).agg({
    "mean_within": "mean",
    "mean_between": "mean",
    "delta_within_minus_between": "mean",
    "cohens_d": "mean",
    "p_value": lambda x: combine_pvalues(x.dropna())[1] if len(x.dropna()) > 0 else np.nan
    })


    agg["mean_within"] = agg["mean_within"].round(3)
    agg["mean_between"] = agg["mean_between"].round(3)
    agg["delta_within_minus_between"] = agg["delta_within_minus_between"].round(3)
    agg["p_value"] = agg["p_value"].apply(lambda x: float(f"{x:.3e}") if pd.notna(x) else np.nan)
    agg["cohens_d"] = agg["cohens_d"].round(2)

    path_agg = os.path.join(cfg.OUTPUT_DIR, "summary_relations_aggregated_mean.csv")
    agg.to_csv(path_agg, index=False, encoding="utf-8-sig")
    print(f"[Saved] {path_agg}")

    # Plots
    dual_dir = os.path.join(cfg.OUTPUT_DIR, "dual_axis")
    plot_dual_axis_bar(agg, dual_dir)

    scatter_dir = os.path.join(cfg.OUTPUT_DIR, "scatter_delta_d")
    plot_scatter_delta_d(agg, scatter_dir)
