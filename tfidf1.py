from collections import Counter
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

# ---------- IDF ----------
def get_idf(tf_dict, data_path='./data/long/set1'):
    allfiles = [f for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))]
    total = len(allfiles)
    freq = {}
    idf = {}

    for tf_word in tf_dict:
        freq[tf_word] = 0
        for filename in allfiles:
            # Track file read I/O
            t1 = time.time()
            get_idf.io_count += 1
            fileoper = Fileoper(cutter, filename=os.path.join(data_path, filename))
            words = fileoper.file2words()
            t2 = time.time()
            get_idf.file_io_time += (t2 - t1)

            if tf_word in words:
                freq[tf_word] += 1

    for tf_word in freq:
        idf[tf_word] = math.log((1 + total) / (1 + freq[tf_word]))
    return idf

get_idf.file_io_time = 0
get_idf.io_count = 0

# ---------- TF-IDF ----------
def get_tfidf(file):
    # Track file read I/O only
    t1 = time.time()
    get_tfidf.io_count += 1
    fileoper = Fileoper(cutter, filename=file)
    words = fileoper.file2words()
    t2 = time.time()
    get_tfidf.file_io_time += (t2 - t1)

    tf = get_tf(words)
    idf = get_idf(tf)

    tfidf = {word: tf[word] * idf[word] for word in tf}
    sorted_tfidf = sorted(tfidf.items(), key=lambda x: x[1], reverse=True)
    return sorted_tfidf

get_tfidf.file_io_time = 0
get_tfidf.io_count = 0

# ---------- Process all files and save results ----------
def process_all_files(data_path="./data/long/set1", output_path="./tfidf-eval-results/"):
    os.makedirs(output_path, exist_ok=True)

    t_start_total = time.time()
    for filename in os.listdir(data_path):
        file_path = os.path.join(data_path, filename)
        if os.path.isfile(file_path):
            sorted_tfidf = get_tfidf(file_path)

            # Save results (excluded from I/O tracking)
            result_file = os.path.join(output_path, f"{filename}")
            with open(result_file, "w", encoding="utf-8") as f:
                for word, score in sorted_tfidf:
                    f.write(f"{word}\t{score:.6f}\n")

            print(f"Saved TF-IDF for {filename} → {result_file}")

    t_end_total = time.time()
    total_io_time = get_tfidf.file_io_time + get_idf.file_io_time
    total_io_count = get_tfidf.io_count + get_idf.io_count

    print("\n=== Performance ===")
    print(f"Total running time: {t_end_total - t_start_total:.2f} seconds")
    print(f"Total file read I/O time: {total_io_time:.2f} seconds")
    print(f"Total file read I/O operations (open/close): {total_io_count}")
    print(f"File read I/O ratio: {total_io_time / (t_end_total - t_start_total) * 100:.2f}%")

# ---------- Run ----------
process_all_files()
