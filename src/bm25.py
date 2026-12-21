"""BM25 Okapi codé sans framework (composant « sans framework » exigé par le sujet)."""
import math
import re
import unicodedata
from collections import Counter

# Petite liste de mots vides français : suffisante pour BM25
STOPWORDS = set("""
a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me
meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes
toi ton tu un une vos votre vous c d j l m n s t y est sont etre avoir ai as a ont
""".split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.docs_tokens]
        self.n_docs = len(docs)
        self.avgdl = sum(self.doc_len) / max(self.n_docs, 1)
        self.tf = [Counter(t) for t in self.docs_tokens]
        df = Counter()
        for toks in self.docs_tokens:
            df.update(set(toks))
        # IDF de BM25 avec le +1 pour éviter les valeurs négatives
        self.idf = {
            term: math.log((self.n_docs - n + 0.5) / (n + 0.5) + 1.0)
            for term, n in df.items()
        }
        # index inversé : terme -> liste des documents qui le contiennent
        self.postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tf):
            for term in tf:
                self.postings.setdefault(term, []).append(i)

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                f = self.tf[i][term]
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] = out.get(i, 0.0) + idf * f * (self.k1 + 1) / denom
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        return sorted(s.items(), key=lambda x: -x[1])[:k]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fusion Reciprocal Rank Fusion, codée sans framework.

    rankings : plusieurs listes d'identifiants triées du meilleur au moins bon.
    score(d) = somme sur les listes de 1 / (k + rang(d)), rang à partir de 1.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])
