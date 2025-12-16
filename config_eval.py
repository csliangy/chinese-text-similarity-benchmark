"""
config_eval.py
Shared configuration (averaged datasets only)
"""

import os

FINAL_RESULTS_DIR = "./final_results"
OUTPUT_DIR = "./eval_summary"

# Only averaged datasets
DATASETS = [os.path.join(FINAL_RESULTS_DIR, f) for f in [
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

SAME_CHAPTER = [(1,3),(4,6),(7,9),(10,12),(13,15),(16,18),(34,36),(40,42)]
SAME_BOOK    = [(1,6),(7,12),(13,18),(19,21),(22,24),(25,27),(34,39),(40,45)]
SAME_AUTHOR  = [(1,18),(19,21),(22,24),(25,27),(28,30),(31,33),(34,39),(40,45)]
SAME_CATEGORY= [(1,18),(19,27),(28,33),(34,39),(40,45)]

RELATIONS = {
    "same_chapter": SAME_CHAPTER,
    "same_book": SAME_BOOK,
    "same_author": SAME_AUTHOR,
    "same_category": SAME_CATEGORY,
}
