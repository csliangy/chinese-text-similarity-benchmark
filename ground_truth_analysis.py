import os
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score
from scipy.stats import spearmanr

# -----------------------------
# CONFIG: your 12 files
# -----------------------------
DATASETS = [os.path.join("./final_results", f) for f in [
    "similarity_result_long_set1.csv",
    "similarity_result_long_set2.csv",
    "similarity_result_long_set3.csv",
    "similarity_result_medium_set1.csv",
    "similarity_result_medium_set2.csv",
    "similarity_result_medium_set3.csv",
    "similarity_result_short_set1.csv",
    "similarity_result_short_set2.csv",
    "similarity_result_short_set3.csv",
    "final_average_similarity_long.csv",
    "final_average_similarity_medium.csv",
    "final_average_similarity_short.csv",
]]

METRICS = [
    "tfidf_cosine",
    "bm25_norm",
    "sbert_cosine",
    "simcse_cosine",
    "sbert_bm25_hybrid",
    "simcse_bm25_hybrid",
]

OUTPUT_DIR = "./eval_summary"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Helper: build index ranges
# -----------------------------
def ranges_to_pairs(ranges):
    """Convert list of (start, end) inclusive ranges into a set of 1-based indices."""
    s = set()
    for a,b in ranges:
        s.update(range(a, b+1))
    return s

def ranges_to_mask(n, ranges):
    """Create an NxN boolean mask (upper triangle) for pairs within any of the given inclusive ranges."""
    mask = np.zeros((n, n), dtype=bool)
    for a,b in ranges:
        for i in range(a, b+1):
            for j in range(a, b+1):
                if i != j:
                    mask[i-1, j-1] = True
    return mask

# Your ground-truth definitions (inclusive ranges)
SAME_CHAPTER = [(1,3),(4,6),(7,9),(10,12),(13,15),(16,18),(34,36),(40,42)]
SAME_BOOK    = [(1,6),(7,12),(13,18),(19,21),(22,24),(25,27),(34,39),(40,45)]
SAME_AUTHOR  = [(1,18),(19,21),(22,24),(25,27),(28,30),(31,33),(34,39),(40,45)]
SAME_CAT     = [(1,18),(19,27),(28,33),(34,39),(40,45)]

RELATIONS = {
    "same_chapter": SAME_CHAPTER,
    "same_book": SAME_BOOK,
    "same_author": SAME_AUTHOR,
    "same_category": SAME_CAT,
}

# -----------------------------
# Helpers for matrix construction
# -----------------------------
def extract_index(s):
    """Try to extract numeric index from a filename-like string. Falls back to None."""
    m = re.findall(r"\d+", str(s))
    return int(m[-1]) if m else None

def build_index_map(df):
    """
    Build a mapping file_name -> index (1..N).
    Prefer numeric suffix if present; otherwise fall back to lexicographic order.
    """
    names = pd.unique(pd.concat([df["file1"], df["file2"]], ignore_index=True))
    # Try numeric extraction
    idxs = [extract_index(x) for x in names]
    if all(i is not None for i in idxs):
        # map by numeric value (assumes your files really are 1..45)
        mapping = {name: extract_index(name) for name in names}
        n = max(mapping.values())
        return mapping, n
    else:
        # fallback: stable sort and assign 1..N
        names_sorted = sorted(names)
        mapping = {name: i+1 for i, name in enumerate(names_sorted)}
        n = len(names_sorted)
        return mapping, n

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

def labels_from_mask(mask):
    return mask[np.triu_indices_from(mask, k=1)].astype(int)

# -----------------------------
# Metrics
# -----------------------------
def cohen_d(within_vals, between_vals):
    """Effect size between two distributions."""
    m1, m2 = within_vals.mean(), between_vals.mean()
    s1, s2 = within_vals.std(ddof=1), between_vals.std(ddof=1)
    # pooled std
    n1, n2 = len(within_vals), len(between_vals)
    sp = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / max(n1+n2-2, 1))
    return (m1 - m2) / sp if sp > 0 else 0.0

def precision_at_k(scores, labels, k):
    """scores/labels are 1D arrays (upper triangle). Higher is more positive."""
    order = np.argsort(-scores)
    topk = labels[order][:k]
    return topk.mean() if k <= len(topk) else np.nan

# -----------------------------
# Main evaluation
# -----------------------------
all_results = []

for dataset in DATASETS:
    if not os.path.exists(dataset):
        print(f"[WARN] Missing file: {dataset} — skipped.")
        continue

    df = pd.read_csv(dataset)
    if not {"file1","file2"}.issubset(df.columns):
        raise ValueError(f"{dataset} must have columns: file1, file2, ...")

    name_to_idx, n = build_index_map(df)
    # Pre-build relation masks
    relation_masks = {rel: ranges_to_mask(n, RELATIONS[rel]) for rel in RELATIONS}

    # Precompute “between” mask (anything that is not within for that relation, excluding diagonal)
    tri_idx = np.triu_indices(n, k=1)

    for metric in METRICS:
        if metric not in df.columns:
            print(f"[WARN] {metric} not in {dataset} — skipped.")
            continue

        M = build_matrix(df, metric, name_to_idx, n)
        sims = upper_triangle(M)

        for rel_name, mask in relation_masks.items():
            y_true = labels_from_mask(mask)
            # between = complement of relation (upper triangle)
            between_mask = np.zeros_like(mask, dtype=bool)
            between_mask[~mask] = True
            np.fill_diagonal(between_mask, False)
            y_between = between_mask[np.triu_indices_from(between_mask, k=1)]

            within_vals = sims[y_true == 1]
            between_vals = sims[y_true == 0]

            # Core metrics
            try:
                auc = roc_auc_score(y_true, sims)
            except ValueError:
                auc = np.nan  # degenerate label distributions
            ap = average_precision_score(y_true, sims) if (y_true.sum() > 0) else np.nan
            p_at_45 = precision_at_k(sims, y_true, 45)
            p_at_90 = precision_at_k(sims, y_true, 90)
            p_at_225 = precision_at_k(sims, y_true, 225)
            delta = float(within_vals.mean() - between_vals.mean())
            d = cohen_d(within_vals, between_vals)
            rho, _ = spearmanr(y_true, sims)

            all_results.append({
                "dataset": dataset,
                "relation": rel_name,
                "metric": metric,
                "auc": auc,
                "avg_precision": ap,
                "precision@45": p_at_45,
                "precision@90": p_at_90,
                "precision@225": p_at_225,
                "mean_within": float(within_vals.mean()),
                "mean_between": float(between_vals.mean()),
                "delta_within_minus_between": delta,
                "cohens_d": d,
                "spearman_rho": float(rho),
                "n_pairs_pos": int(y_true.sum()),
                "n_pairs_neg": int((y_true==0).sum()),
            })

# Save detailed results
res_df = pd.DataFrame(all_results)
detail_path = os.path.join(OUTPUT_DIR, "algorithm_eval_details.csv")
res_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
print(f"[Saved] {detail_path}")

# Also produce a compact leaderboard (mean across datasets)
if not res_df.empty:
    agg = (res_df
           .groupby(["relation","metric"], as_index=False)
           .agg({
               "auc":"mean",
               "avg_precision":"mean",
               "precision@45":"mean",
               "precision@90":"mean",
               "precision@225":"mean",
               "delta_within_minus_between":"mean",
               "cohens_d":"mean",
               "spearman_rho":"mean"
           })
           .sort_values(["relation","auc"], ascending=[True, False])
           )
    leaderboard_path = os.path.join(OUTPUT_DIR, "leaderboard_mean_across_datasets.csv")
    agg.to_csv(leaderboard_path, index=False, encoding="utf-8-sig")
    print(f"[Saved] {leaderboard_path}")

    # Optional: per‐relation winners
    winners = (agg
               .sort_values(["relation","auc"], ascending=[True, False])
               .groupby("relation")
               .head(1))
    winners_path = os.path.join(OUTPUT_DIR, "winners_by_relation.csv")
    winners.to_csv(winners_path, index=False, encoding="utf-8-sig")
    print(f"[Saved] {winners_path}")
else:
    print("[WARN] No results aggregated — check input files/columns.")


import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid", font_scale=1.2)

# ==========================================
# Visualization 1: Leaderboard by Relation
# ==========================================
if not res_df.empty:
    for rel in res_df["relation"].unique():
        subset = (
            res_df[res_df["relation"] == rel]
            .groupby("metric", as_index=False)
            .agg({"auc": "mean", "avg_precision": "mean", "cohens_d": "mean"})
        )

        plt.figure(figsize=(8, 5))
        sns.barplot(data=subset, x="auc", y="metric", palette="viridis")
        plt.title(f"ROC-AUC by Algorithm — {rel.replace('_', ' ').title()}")
        plt.xlabel("Mean ROC-AUC across datasets")
        plt.ylabel("Algorithm")
        plt.xlim(0.5, 1.0)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"AUC_bar_{rel}.png"), dpi=300)
        plt.close()

# ==========================================
# Visualization 2: Δ (Within - Between)
# ==========================================
if not res_df.empty:
    for rel in res_df["relation"].unique():
        subset = (
            res_df[res_df["relation"] == rel]
            .groupby("metric", as_index=False)
            .agg({"delta_within_minus_between": "mean"})
        )

        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=subset,
            x="delta_within_minus_between",
            y="metric",
            palette="mako",
        )
        plt.title(f"Within-Between Similarity Gap — {rel.replace('_', ' ').title()}")
        plt.xlabel("Mean Δ (Within - Between)")
        plt.ylabel("Algorithm")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"Delta_gap_{rel}.png"), dpi=300)
        plt.close()

# ==========================================
# Visualization 3: Multi-metric Heatmap
# ==========================================
if not res_df.empty:
    agg_rel = (
        res_df.groupby(["relation", "metric"], as_index=False)
        .agg({
            "auc": "mean",
            "avg_precision": "mean",
            "delta_within_minus_between": "mean",
            "cohens_d": "mean",
            "spearman_rho": "mean",
        })
    )

    pivot_auc = agg_rel.pivot(index="metric", columns="relation", values="auc")
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        pivot_auc,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        cbar_kws={"label": "ROC-AUC"},
    )
    plt.title("Algorithm Performance (ROC-AUC across Relations)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Heatmap_AUC_overview.png"), dpi=300)
    plt.close()

# ==========================================
# Visualization 4: ROC Curves for a Selected Dataset
# ==========================================
from sklearn.metrics import roc_curve

SELECTED_DATASET = res_df["dataset"].unique()[0] if not res_df.empty else None

if SELECTED_DATASET:
    df_sel = res_df[res_df["dataset"] == SELECTED_DATASET]
    print(f"Plotting ROC Curves for {SELECTED_DATASET}")

    # Example relation to show (same_book)
    rel = "same_book"
    if rel in RELATIONS:
        # Load one similarity matrix for demonstration
        df_sim = pd.read_csv(SELECTED_DATASET)
        name_to_idx, n = build_index_map(df_sim)
        mask = ranges_to_mask(n, RELATIONS[rel])
        y_true = labels_from_mask(mask)
        tri_idx = np.triu_indices(n, k=1)

        plt.figure(figsize=(7, 6))
        for metric in METRICS:
            if metric not in df_sim.columns:
                continue
            M = build_matrix(df_sim, metric, name_to_idx, n)
            sims = upper_triangle(M)
            fpr, tpr, _ = roc_curve(y_true, sims)
            plt.plot(fpr, tpr, label=f"{metric} (AUC={roc_auc_score(y_true, sims):.3f})")

        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curves — {rel.replace('_',' ').title()} ({SELECTED_DATASET})")
        plt.legend()
        plt.tight_layout()
        # Sanitize dataset name for Windows file saving
        dataset_safe = os.path.basename(SELECTED_DATASET).replace(".csv", "")
        plt.savefig(os.path.join(OUTPUT_DIR, f"ROC_{rel}_{dataset_safe}.png"), dpi=300)
        plt.close()

