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
    Intermediate GPU-only version for benchmarking.
    - Computations moved to GPU where possible (SBERT + SimCSE).
    - Sequential document-level embedding computation (no batching).
    - Includes detailed timing for comparison with CPU baseline.
    """
    def __init__(self, cutter, folder, output_csv,
                 sbert_model_name="moka-ai/m3e-base",
                 simcse_model_name="hellonlp/simcse-roberta-base-zh",
                 local_dir="./local_model",
                 chunk_size=512,
                 alpha_sbert=0.7,
                 alpha_simcse=0.7):
        self.cutter = cutter
        self.folder = folder
        self.output_csv = output_csv
        self.chunk_size = chunk_size
        self.alpha_sbert = alpha_sbert
        self.alpha_simcse = alpha_simcse

        # Detect GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"💻 Using device: {self.device}")

        # SBERT
        self.sbert_model_name = sbert_model_name
        self.sbert_local_dir = os.path.join(local_dir, "sbert")
        self.sbert_model = None
        self._init_sbert_model()

        # SimCSE (GPU)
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
                self.sbert_model = SentenceTransformer(self.sbert_local_dir, device=str(self.device))
            except:
                self.sbert_model = None
        if self.sbert_model is None:
            self.sbert_model = SentenceTransformer(self.sbert_model_name, device=str(self.device))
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

    def _chunk_text(self, text):
        return [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size)]

    # ------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------
    def compute_sbert_embeddings(self):
        """Compute SBERT embeddings sequentially on GPU."""
        start = time.perf_counter()
        embeddings = []
        for text in self.sentences:
            chunks = self._chunk_text(text)
            chunk_embeds = self.sbert_model.encode(
                chunks, convert_to_tensor=True, show_progress_bar=False
            )
            chunk_embeds = torch.mean(chunk_embeds, dim=0).cpu().numpy()
            embeddings.append(chunk_embeds)
        elapsed = time.perf_counter() - start
        print(f"🧠 SBERT embeddings computed in {elapsed:.2f} s (GPU)")
        return np.array(embeddings)

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)

    def get_simcse_embedding(self, sentence):
        """Sequential per-document SimCSE embedding on GPU."""
        inputs = self.simcse_tokenizer(sentence, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.simcse_model(**inputs)
            emb = self.mean_pooling(outputs, inputs["attention_mask"])
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            return emb.squeeze(0).cpu().numpy()

    # ------------------------------------------------------
    # Similarities
    # ------------------------------------------------------
    def compute_simcse_embeddings(self):
        start = time.perf_counter()
        simcse_embs = np.stack([self.get_simcse_embedding(text) for text in self.sentences])
        elapsed = time.perf_counter() - start
        print(f"🧠 SimCSE embeddings computed in {elapsed:.2f} s (GPU)")
        return simcse_embs

    def compute_bm25_norm(self):
        start = time.perf_counter()
        bm25 = BM25Okapi(self.tokenized)
        vectors = np.array([bm25.get_scores(doc) for doc in self.tokenized])
        norm = (vectors - vectors.min()) / (vectors.max() - vectors.min() + 1e-8)
        cos = cosine_similarity(norm)
        elapsed = time.perf_counter() - start
        print(f"📚 BM25 normalized similarity computed in {elapsed:.2f} s")
        return cos

    def cosine_matrix(self, embeddings):
        return cosine_similarity(embeddings)

    def hybrid(self, emb_cos, bm25_cos, alpha):
        return alpha * emb_cos + (1 - alpha) * bm25_cos

    # ------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------
    def run(self):
        print("🚀 Running intermediate GPU-only hybrid similarity pipeline...")
        total_start = time.perf_counter()

        self.load_files()

        sbert_emb = self.compute_sbert_embeddings()
        sbert_cos = self.cosine_matrix(sbert_emb)

        simcse_embs = self.compute_simcse_embeddings()
        simcse_cos = self.cosine_matrix(simcse_embs)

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
                    round(bm25_norm[i][j], 4),
                    round(sbert_cos[i][j], 4),
                    round(simcse_cos[i][j], 4),
                    round(sbert_bm25_hybrid[i][j], 4),
                    round(simcse_bm25_hybrid[i][j], 4)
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
        print(f"✅ Total pipeline time: {total_elapsed:.2f} s")
