"""Niveau 0 (LLM seul) et niveau 1 (RAG).

Chaque niveau expose answer(question) -> dict avec au minimum :
  text, prompt_tokens, completion_tokens, latency_s, retrieved (liste de pid)
"""
import config
from src.llm import chat
from src.retrieval import HybridRetriever, format_passages


def level0(question: str, seed: int = config.SEED) -> dict:
    """La référence : même LLM, même prompt système, sans documents ni outils."""
    out = chat([
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ], seed=seed)
    out["retrieved"] = []
    return out


class Level1:
    """RAG : recherche hybride, passages numérotés, citations, droit au « je ne sais pas »."""

    def __init__(self, retriever: HybridRetriever | None = None):
        self.retriever = retriever or HybridRetriever()

    def __call__(self, question: str, seed: int = config.SEED) -> dict:
        passages = self.retriever.search(question, k=config.TOP_K)
        system = config.SYSTEM_PROMPT + "\n\n" + config.RAG_INSTRUCTIONS
        user = f"Passages :\n{format_passages(passages)}\n\nQuestion : {question}"
        out = chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ], seed=seed)
        out["retrieved"] = [p["pid"] for p in passages]
        out["retrieved_fiches"] = [p["fiche_id"] for p in passages]
        return out


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[2:]) or "Comment refaire une carte d'identité perdue ?"
    level = sys.argv[1] if len(sys.argv) > 1 else "0"
    if level == "0":
        res = level0(q)
    elif level == "3b":
        res = Level1(HybridRetriever(rerank=True))(q)
    else:
        res = Level1()(q)
    print(res["text"])
    print(f"\n-- {res['prompt_tokens']}+{res['completion_tokens']} tokens, {res['latency_s']} s")
    if res["retrieved"]:
        print("-- passages :", res["retrieved"])
