import os
import chardet

def safe_readlines(filename):
    """
    Safely read text file using detected encoding.
    Automatically normalizes GB2312/GBK → GB18030.
    """
    try:
        with open(filename, "rb") as f:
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
        print(f"⚠️ [Warning] Failed to read {filename}: {e}")
        return []


def fileManipulation(src_root="./data/long", short_root="./data/short", medium_root="./data/medium", short_ratio=0.2, medium_ratio=0.5):
    """
    Create shortened and medium-length copies of text files in a mirrored folder structure.
    Uses chardet to safely detect encodings (handles UTF-8, GBK, GB2312, GB18030, etc.)
    """

    os.makedirs(short_root, exist_ok=True)
    os.makedirs(medium_root, exist_ok=True)

    for root, dirs, files in os.walk(src_root):
        rel_path = os.path.relpath(root, src_root)
        short_dir = os.path.join(short_root, rel_path)
        medium_dir = os.path.join(medium_root, rel_path)
        os.makedirs(short_dir, exist_ok=True)
        os.makedirs(medium_dir, exist_ok=True)

        for file in files:
            if not file.lower().endswith(".txt"):
                continue

            src_file = os.path.join(root, file)
            short_file = os.path.join(short_dir, file)
            medium_file = os.path.join(medium_dir, file)

            # ✅ Safe read with encoding detection
            lines = safe_readlines(src_file)
            n_lines = len(lines)
            if n_lines == 0:
                print(f"⚠️ Empty or unreadable file skipped: {src_file}")
                continue

            short_cutoff = max(1, int(n_lines * short_ratio))
            medium_cutoff = max(1, int(n_lines * medium_ratio))

            with open(short_file, "w", encoding="utf-8") as f:
                f.writelines(line + "\n" for line in lines[:short_cutoff])

            with open(medium_file, "w", encoding="utf-8") as f:
                f.writelines(line + "\n" for line in lines[:medium_cutoff])

            print(f"✅ {src_file} → short:{short_cutoff} lines, medium:{medium_cutoff} lines")


if __name__ == "__main__":
    fileManipulation(
        src_root="./data/long",
        short_root="./data/short",
        medium_root="./data/medium",
        short_ratio=0.2,
        medium_ratio=0.5
    )
