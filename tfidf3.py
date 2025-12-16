from collections import Counter, defaultdict
import os
import math
import time
from fileoper import Fileoper
from cutword import Cutter

cutter = Cutter(want_long_word=True)

def compute_tfidf_and_save(data_path="./data/long/set1", output_path="./results-method3/"):
    os.makedirs(output_path, exist_ok=True)  # create output folder

    f = []
    freq = defaultdict(lambda: defaultdict(int))  # 每个文件的词频
    doc_len = defaultdict(int)                   # 每个文件的总词数
    doc_count = defaultdict(int)                 # 词 -> 出现过的文件数
    total_docs = len([name for name in os.listdir(data_path) 
                      if os.path.isfile(os.path.join(data_path, name))])
    
    # Track performance
    total_start = time.time()
    file_read_io_time = 0
    file_read_io_count = 0
    
    # 收集所有文件名
    for (dirpath, dirnames, filenames) in os.walk(data_path):
        f.extend(filenames)
    
    # 遍历文件，统计词频
    for filename in f:
        file_path = os.path.join(data_path, filename)
        
        # Track file read I/O
        t1 = time.time()
        file_read_io_count += 1
        fileoper = Fileoper(cutter, filename=file_path)
        currfile = fileoper.file2words()
        t2 = time.time()
        file_read_io_time += (t2 - t1)

        words_in_doc = set()
        for word in currfile:
            freq[filename][word] += 1
            doc_len[filename] += 1
            words_in_doc.add(word)
        # 更新文档频数（DF）
        for word in words_in_doc:
            doc_count[word] += 1
    
    # 计算 TF-IDF 并保存到文件
    for filename in f:
        tfidf_dict = {}
        for word, count in freq[filename].items():
            tf = count / doc_len[filename]
            idf = math.log((1 + total_docs) / (1 + doc_count[word]))  # 平滑修正
            tfidf_dict[word] = round(tf * idf, 6)
        
        # 排序 TF-IDF
        sorted_tfidf = sorted(tfidf_dict.items(), key=lambda x: x[1], reverse=True)
        
        # 保存到新文件夹 (excluded from I/O stats)
        result_file = os.path.join(output_path, f"{filename}")
        with open(result_file, "w", encoding="utf-8") as f_out:
            for word, score in sorted_tfidf:
                f_out.write(f"{word}\t{score:.6f}\n")
        
        print(f"Saved TF-IDF for {filename} → {result_file}")

    total_end = time.time()
    total_runtime = total_end - total_start

    print("\n=== Performance ===")
    print(f"Total running time: {total_runtime:.2f} seconds")
    print(f"Total file read I/O time: {file_read_io_time:.2f} seconds")
    print(f"Total file read I/O operations (open/close): {file_read_io_count}")
    print(f"File read I/O ratio: {file_read_io_time / total_runtime * 100:.2f}%")

# ---------- Run ----------
compute_tfidf_and_save()
