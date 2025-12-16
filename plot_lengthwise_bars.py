import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------
# Configuration
# -----------------------------
CSV_PATH = "./eval_summary/summary_relations_all_datasets.csv"   # <- your CSV file
OUTDIR = "./figures_lengthwise"
os.makedirs(OUTDIR, exist_ok=True)

ALGO_ORDER = [
    "tfidf_cosine",
    "bm25_norm",
    "sbert_cosine",
    "simcse_cosine",
    "sbert_bm25_hybrid",
    "simcse_bm25_hybrid",
]

PRETTY = {
    "tfidf_cosine": "TF–IDF",
    "bm25_norm": "BM25",
    "sbert_cosine": "SBERT",
    "simcse_cosine": "SimCSE",
    "sbert_bm25_hybrid": "SBERT+BM25",
    "simcse_bm25_hybrid": "SimCSE+BM25",
}

LENGTH_MAP = {
    "final_average_similarity_long": "Long",
    "final_average_similarity_medium": "Medium",
    "final_average_similarity_short": "Short",
}

RELATIONS = ["same_chapter", "same_book", "same_author", "same_category"]

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv(CSV_PATH)

df["length"] = df["dataset"].map(LENGTH_MAP)
df = df[df["metric"].isin(ALGO_ORDER)]

# -----------------------------
# Plotting Helper
# -----------------------------
def plot_relation_bars(relation_name):
    sub = df[df["relation"] == relation_name]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.subplots_adjust(wspace=1)
    #plt.tight_layout()

    x = np.arange(len(ALGO_ORDER))
    width = 0.25

    for i, length in enumerate(["Long", "Medium", "Short"]):
        group = sub[sub["length"] == length]
        group = group.set_index("metric").reindex(ALGO_ORDER)

        delta_vals = group["delta_within_minus_between"].values
        d_vals = group["cohens_d"].values

        # ---- Δ Bars ----
        axes[0].bar(
            x + i * width,
            delta_vals,
            width=width,
            label=length,
            edgecolor="black"
        )

        # ---- Cohen's d Bars ----
        axes[1].bar(
            x + i * width,
            d_vals,
            width=width,
            label=length,
            edgecolor="black"
        )

    pretty_names = [PRETTY[m] for m in ALGO_ORDER]
    xticks = x + width

    # ---- Left Plot (Δ) ----
    axes[0].set_title("Δ (Within–Between)")
    #axes[0].set_ylabel("Mean Separation Δ")
    axes[0].set_xticks(xticks)
    axes[0].set_xticklabels(pretty_names, rotation=30)
    axes[0].grid(axis="y", alpha=0.3)

    # ---- Right Plot (Cohen's d) ----
    axes[1].set_title("Cohen’s d (Effect Size)")
    #axes[1].set_ylabel("Effect Size d")
    axes[1].set_xticks(xticks)
    axes[1].set_xticklabels(pretty_names, rotation=30)
    axes[1].grid(axis="y", alpha=0.3)

    axes[1].legend(title="Text Length", frameon=True)

    fig.suptitle(
        f"Length-wise Performance Comparison — {relation_name.replace('_',' ').title()}",
        fontsize=13,
        y=1.02,
    )

    plt.tight_layout()
    outpath = os.path.join(OUTDIR, f"lengthwise_bar_{relation_name}.png")
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Saved] {outpath}")

# -----------------------------
# Main Execution
# -----------------------------
for rel in RELATIONS:
    plot_relation_bars(rel)

print("✅ All length-wise bar charts generated.")
