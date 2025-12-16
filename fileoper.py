import os
import unicodedata
import chardet


class Fileoper:
    def __init__(self, cutter, stopwordfile="stoptext_zh.txt", filename=""):
        self.filename = filename
        self.cutter = cutter
        with open(stopwordfile, "r", encoding="utf-8") as f:
            self.stopwordset = set(line.strip() for line in f if line.strip())

    def is_in_stopwords(self, word):
        return word in self.stopwordset

    def is_punctuation_or_symbol(self, word):
        """Return True if the word is entirely punctuation or symbol."""
        word = word.strip()
        for ch in word:
            cat = unicodedata.category(ch)
            if not (cat.startswith("P") or cat.startswith("S")):
                return False
        return True

    def _safe_readlines(self):
        """
        Safely read text file using detected encoding.
        Automatically normalizes GB2312/GBK → GB18030.
        """
        try:
            with open(self.filename, "rb") as f:
                raw_data = f.read()

            detected = chardet.detect(raw_data)
            enc = detected.get("encoding") or "utf-8"

            # Normalize suspicious encodings
            if enc.lower() in ["gb2312", "gbk"]:
                enc = "gb18030"
            elif enc.lower() in ["ascii", "windows-1252"]:
                enc = "utf-8"

            try:
                text = raw_data.decode(enc, errors="ignore")
            except Exception:
                # Try fallback order
                for fallback in ["gb18030", "utf-8"]:
                    try:
                        text = raw_data.decode(fallback, errors="ignore")
                        break
                    except Exception:
                        continue
                else:
                    text = raw_data.decode("utf-8", errors="ignore")

            return text.splitlines()

        except Exception as e:
            print(f"⚠️ [Warning] Failed to read {self.filename}: {e}")
            return []

    def file2words(self):
        """
        Read the file safely and return a list of valid tokens (filtered by stopwords and punctuation).
        """
        result = []
        corpus = self._safe_readlines()
        for line in corpus:
            line = line.strip()
            if not line:
                continue
            temp = self.cutter.cutword(line)
            for word in temp:
                if (not self.is_punctuation_or_symbol(word)) and (not self.is_in_stopwords(word)):
                    result.append(word)
        return result

    def safe_write_scores(self, output_path, filename, sorted_tfidf):
        """
        Safely write TF-IDF or other scores to UTF-8 file.
        """
        os.makedirs(output_path, exist_ok=True)
        result_file = os.path.join(output_path, filename)
        with open(result_file, "w", encoding="utf-8") as f_out:
            for word, score in sorted_tfidf:
                f_out.write(f"{word}\t{score:.6f}\n")
