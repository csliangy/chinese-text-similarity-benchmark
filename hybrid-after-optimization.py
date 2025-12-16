import os
import time
import pandas as pd
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from fileoper import Fileoper
from cutword import Cutter


class HybridSimilarity:
    """
    Optimized GPU + vectorized version.
    - SBERT: batch vectorized inference on GPU.
    - SimCSE: batched encoding with shared tensor ops on GPU.
    - BM25 and hybrid: vectorized with PyTorch tensors.
    - Includes timing logs for benchmarking.
    """
    def __init__(self, cutter, folder, output_csv,
                 sbert_model_name="moka-ai/m3e-base",
                 simcse_model_name="hellonlp/simcse-roberta-base-zh",
                 local_dir="./local_model",
                 chunk_size=512,
                 batch_size=8,
                 alpha_sbert=0.7,
                 alpha_simcse=0.7):
        self.cutter = cutter
        self.folder = folder
        self.output_csv = output_csv
        self.chunk_size = chunk_size
        self.batch_size = batch_size
        self.alpha_sbert = alpha_sbert
        self.alpha_simcse = alpha_simcse

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # SBERT
        self.sbert_model_name = sbert_model_name
        self.sbert_local_dir = os.path.join(local_dir, "sbert")
        self.sbert_model = None
        self._init_sbert_model()

        # SimCSE
        self.simcse_model_name = simcse_model_name
        self.simcse_tokenizer = BertTokenizer.from_pretrained(simcse_model_name)
        self.simcse_model = BertModel.from_pretrained(simcse_model_name).to(self.device)
        self.simcse_model.eval()

        # File data
        self.files = []
        self.sentences = []
        self.tokenized = []

    # ------------------------------------------------------
    # Initialization
    # ------------------------------------------------------
    def _init_sbert_model(self):
        if os.path.exists(self.sbert_local_dir) and os.listdir(self.sbert_local_dir):
            try:
                self.sbert_model = SentenceTransformer(self.sbert_local_dir, device=self.device)
            except:
                self.sbert_model = None
        if self.sbert_model is None:
            self.sbert_model = SentenceTransformer(self.sbert_model_name, device=self.device)
            os.makedirs(self.sbert_local_dir, exist_ok=True)
            self.sbert_model.save(self.sbert_local_dir)

    # ------------------------------------------------------
    # File loading
    # ------------------------------------------------------
    def load_files(self):
        start = time.perf_counter()
        for fname in sorted(os.listdir(self.folder)):
            if fname.endswith(".txt"):
                file_path = os.path.join(self.folder, fname)
                fileoper = Fileoper(self.cutter, filename=file_path)
                words = fileoper.file2words()
                self.files.append(fname)
                self.sentences.append(" ".join(words))
                self.tokenized.append(words)
        print(f"📁 Loaded {len(self.files)} files in {time.perf_counter() - start:.2f} s")

    # ------------------------------------------------------
    # SBERT embeddings (GPU batched)
    # ------------------------------------------------------
    def compute_sbert_embeddings(self):
        start = time.perf_counter()
        with torch.no_grad():
            emb = self.sbert_model.encode(
                self.sentences,
                batch_size=self.batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=self.device
            )
        elapsed = time.perf_counter() - start
        print(f"🧠 SBERT embeddings computed (batched GPU) in {elapsed:.2f} s")
        return emb

    # ------------------------------------------------------
    # SimCSE embeddings (batched tensorized)
    # ------------------------------------------------------
    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)

    def compute_simcse_embeddings(self):
        start = time.perf_counter()
        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(self.sentences), self.batch_size):
                batch = self.sentences[i:i+self.batch_size]
                inputs = self.simcse_tokenizer(
                    batch,
                    truncation=True,
                    max_length=512,
                    padding=True,
                    return_tensors="pt"
                ).to(self.device)
                outputs = self.simcse_model(**inputs)
                pooled = self.mean_pooling(outputs, inputs["attention_mask"])
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_embeddings.append(pooled.cpu())
        all_embeddings = torch.cat(all_embeddings, dim=0)
        elapsed = time.perf_counter() - start
        print(f"🧠 SimCSE embeddings computed (vectorized GPU) in {elapsed:.2f} s")
        return all_embeddings

    # ------------------------------------------------------
    # BM25 normalized similarity
    # ------------------------------------------------------
    def compute_bm25_norm(self):
        start = time.perf_counter()
        bm25 = BM25Okapi(self.tokenized)
        scores = np.array([bm25.get_scores(doc) for doc in self.tokenized], dtype=np.float32)
        norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        cos = cosine_similarity(norm)
        elapsed = time.perf_counter() - start
        print(f"📚 BM25 normalized similarity computed in {elapsed:.2f} s")
        return torch.tensor(cos, dtype=torch.float32)

    # ------------------------------------------------------
    # Cosine and hybrid
    # ------------------------------------------------------
    def cosine_matrix(self, embeddings):
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return torch.mm(embeddings, embeddings.T)

    def hybrid(self, emb_cos, bm25_cos, alpha):
        return alpha * emb_cos + (1 - alpha) * bm25_cos

    # ------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------
    def run(self):
        print("⚡ Running optimized hybrid similarity pipeline (GPU + vectorized)...")
        total_start = time.perf_counter()

        self.load_files()

        sbert_emb = self.compute_sbert_embeddings()
        sbert_cos = self.cosine_matrix(sbert_emb)

        simcse_emb = self.compute_simcse_embeddings()
        simcse_cos = self.cosine_matrix(simcse_emb)

        bm25_norm = self.compute_bm25_norm()

        start = time.perf_counter()
        sbert_bm25_hybrid = self.hybrid(sbert_cos, bm25_norm, self.alpha_sbert)
        simcse_bm25_hybrid = self.hybrid(simcse_cos, bm25_norm, self.alpha_simcse)
        print(f"⚖️ Hybrids computed in {time.perf_counter() - start:.2f} s")

        start = time.perf_counter()
        results = []
        for i, f1 in enumerate(self.files):
            for j, f2 in enumerate(self.files):
                results.append([
                    os.path.splitext(f1)[0],
                    os.path.splitext(f2)[0],
                    round(bm25_norm[i][j].item(), 4),
                    round(sbert_cos[i][j].item(), 4),
                    round(simcse_cos[i][j].item(), 4),
                    round(sbert_bm25_hybrid[i][j].item(), 4),
                    round(simcse_bm25_hybrid[i][j].item(), 4)
                ])
        df = pd.DataFrame(results, columns=[
            "file1", "file2",
            "bm25_norm",
            "sbert_cosine",
            "simcse_cosine",
            "sbert_bm25_hybrid",
            "simcse_bm25_hybrid"
        ])
        os.makedirs(os.path.dirname(self.output_csv), exist_ok=True)
        df.to_csv(self.output_csv, index=False, encoding="utf-8-sig")
        print(f"💾 Results saved to {self.output_csv} in {time.perf_counter() - start:.2f} s")

        total_elapsed = time.perf_counter() - total_start
        print(f"✅ Total optimized pipeline time: {total_elapsed:.2f} s")
