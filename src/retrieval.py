"""Recherche hybride : BM25 (maison) + embeddings, fusionnés par RRF (maison)."""
import json
from functools import lru_cache

import numpy as np

import config
from src.bm25 import BM25, rrf


def load_passages() -> list[dict]:
    with open(config.PASSAGES_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class HybridRetriever:
    def __init__(self, passages: list[dict] | None = None, use_dense: bool = True,
                 rerank: bool = False):
        self.passages = passages or load_passages()
        texts = [f"{p['titre']} — {p['section']} : {p['text']}" for p in self.passages]
        self.texts = texts
        self.rerank = rerank
        if rerank:
            self.reranker = _reranker()
        self.bm25 = BM25(texts)
        self.use_dense = use_dense
        if use_dense:
            self.encoder = _encoder()
            self.emb = self._load_or_build_embeddings(texts)

    def _load_or_build_embeddings(self, texts):
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        path = config.INDEX_DIR / "embeddings.npy"
        if path.exists():
            emb = np.load(path)
            if len(emb) == len(texts):
                return emb
        # e5 attend le préfixe « passage: » pour les documents
        emb = self.encoder.encode(
            ["passage: " + t for t in texts], batch_size=32,
            normalize_embeddings=True, show_progress_bar=True,
        )
        np.save(path, emb)
        return emb

    def dense_search(self, query: str, k: int) -> list[int]:
        q = self.encoder.encode(["query: " + query], normalize_embeddings=True)[0]
        sims = self.emb @ q
        return list(np.argsort(-sims)[:k])

    def search(self, query: str, k: int = config.TOP_K) -> list[dict]:
        bm25_ids = [i for i, _ in self.bm25.search(query, config.CANDIDATES)]
        rankings = [bm25_ids]
        if self.use_dense:
            rankings.append(self.dense_search(query, config.CANDIDATES))
        if not self.rerank:
            fused = rrf(rankings, k=config.RRF_K)[:k]
            return [self.passages[i] | {"score": round(s, 5)} for i, s in fused]

        # Niveau 3b : un cross-encoder relit chaque couple (question, passage) en entier
        # et reclasse les meilleurs candidats de la fusion RRF.
        candidats = [i for i, _ in rrf(rankings, k=config.RRF_K)[:config.RERANK_CANDIDATES]]
        scores = self.reranker.predict([(query, self.texts[i]) for i in candidats])
        ordre = sorted(zip(candidats, scores), key=lambda x: -float(x[1]))[:k]
        return [self.passages[i] | {"score": round(float(s), 5)} for i, s in ordre]


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=512)


def format_passages(passages: list[dict]) -> str:
    """Passages numérotés [1], [2]... à placer dans le prompt."""
    return "\n\n".join(
        f"[{i}] {p['titre']} — {p['section']} ({p['url']})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
