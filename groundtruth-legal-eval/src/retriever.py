import re
from collections import defaultdict
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

def chunk_documents(corpus: list[dict], chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """Splits long legal opinions into overlapping character chunks while keeping doc_id metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)
    for doc in corpus:
        text = doc["text"]
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if len(piece) < 100:
                continue
            chunks.append({
                "chunk_id": f"{doc['doc_id']}_{start}",
                "doc_id": doc["doc_id"],
                "category": doc["category"],
                "text": piece,
            })
    return chunks

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

class LegalRetriever:
    def __init__(
        self,
        corpus: list[dict],
        chunk_size: int = 1000,
        overlap: int = 150,
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
        rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.chunks = chunk_documents(corpus, chunk_size=chunk_size, overlap=overlap)
        self.embed_model = SentenceTransformer(embed_model_name)
        self.reranker = CrossEncoder(rerank_model_name)

        texts = [c["text"] for c in self.chunks]
        print(f"Indexing {len(texts)} chunks (chunk_size={chunk_size}, overlap={overlap})...")

        # 1. Dense embeddings (normalized so dot product == cosine similarity)
        self.embeddings = self.embed_model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )

        # 2. Sparse BM25 index
        tokenized = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def _dedupe_doc_ids(self, chunk_indices: list[int], top_k: int) -> list[str]:
        seen = set()
        doc_ids = []
        for idx in chunk_indices:
            did = self.chunks[idx]["doc_id"]
            if did not in seen:
                seen.add(did)
                doc_ids.append(did)
            if len(doc_ids) >= top_k:
                break
        return doc_ids

    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int = 10, candidate_k: int = 30) -> list[str]:
        """Returns top_k unique doc_ids for the given retrieval mode."""
        q_emb = self.embed_model.encode([query], normalize_embeddings=True)[0]
        dense_scores = np.dot(self.embeddings, q_emb)
        dense_ranked = np.argsort(-dense_scores)[:candidate_k].tolist()

        if mode == "dense_only":
            return self._dedupe_doc_ids(dense_ranked, top_k)

        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_ranked = np.argsort(-bm25_scores)[:candidate_k].tolist()

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[int, float] = defaultdict(float)
        rrf_k = 60
        for rank, idx in enumerate(dense_ranked):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_ranked):
            rrf_scores[idx] += 1.0 / (rrf_k + rank + 1)

        hybrid_ranked = [idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_k]]

        if mode == "hybrid":
            return self._dedupe_doc_ids(hybrid_ranked, top_k)

        if mode == "hybrid_rerank":
            pairs = [(query, self.chunks[idx]["text"]) for idx in hybrid_ranked]
            rerank_scores = self.reranker.predict(pairs)
            reranked = [
                hybrid_ranked[i] for i in np.argsort(-rerank_scores).tolist()
            ]
            return self._dedupe_doc_ids(reranked, top_k)

        raise ValueError(f"Unknown retrieval mode: {mode}")