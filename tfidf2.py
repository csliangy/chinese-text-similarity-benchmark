from collections import Counter, defaultdict
import os
import math
import time
from fileoper import Fileoper
from cutword import Cutter

cutter = Cutter(want_long_word=True)

# ---------- TF ----------
def get_tf(doc):
    term_count = Counter(doc)
    total_terms = sum(term_count.values())
    return {word: count / total_terms for word, count in term_count.items()}

# ---------- Precompute IDF ----------
def compute_idf(data_path="./data/long/set1"):
    doc_freq = defaultdict(int)
    all_files = [f for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))]
    total_docs = len(all_files)

    for filename in all_files:
        t1 = time.time()  # track read I/O
        compute_idf.io_count += 1
        fileoper = Fileoper(cutter, filename=os.path.join(data_path, filename))
        words = set(fileoper.file2words())  # count each word once per doc
        t2 = time.time()
        compute_idf.file_io_time += (t2 - t1)

        for w in words:
            doc_freq[w] += 1

    idf = {w: math.log((1 + total_docs) / (1 + df)) for w, df in doc_freq.items()}
    return idf

compute_idf.file_io_time = 0
compute_idf.io_count = 0

# ---------- TF-IDF for a single file ----------
def get_tfidf(file, idf):
    t1 = time.time()  # track read I/O
    get_tfidf.io_count += 1
    fileoper = Fileoper(cutter, filename=file)
    words = fileoper.file2words()
    t2 = time.time()
    get_tfidf.file_io_time += (t2 - t1)

    tf = get_tf(words)
    tfidf = {w: tf[w] * idf.get(w, math.log((1 + len(idf)) / 1)) for w in tf}
    return tfidf

get_tfidf.file_io_time = 0
get_tfidf.io_count = 0

# ---------- Process all files and save results ----------
def save_tfidf_results(data_path="./data/long/set1", output_path="./results-method2/"):
    os.makedirs(output_path, exist_ok=True)

    t_start_total = time.time()
    idf = compute_idf(data_path)
    all_files = [f for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))]

    for filename in all_files:
        file_path = os.path.join(data_path, filename)
        tfidf = get_tfidf(file_path, idf)

        # Sort TF-IDF descending
        sorted_tfidf = sorted(tfidf.items(), key=lambda x: x[1], reverse=True)

        # Save results (excluded from I/O tracking)
        result_file = os.path.join(output_path, f"{filename}")
        with open(result_file, "w", encoding="utf-8") as f:
            for word, score in sorted_tfidf:
                f.write(f"{word}\t{score:.6f}\n")

        print(f"Saved TF-IDF for {filename} → {result_file}")

    t_end_total = time.time()
    total_io_time = compute_idf.file_io_time + get_tfidf.file_io_time
    total_io_count = compute_idf.io_count + get_tfidf.io_count

    print("\n=== Performance ===")
    print(f"Total running time: {t_end_total - t_start_total:.2f} seconds")
    print(f"Total file read I/O time: {total_io_time:.2f} seconds")
    print(f"Total file read I/O operations (open/close): {total_io_count}")
    print(f"File read I/O ratio: {total_io_time / (t_end_total - t_start_total) * 100:.2f}%")

# ---------- Run ----------
save_tfidf_results()
