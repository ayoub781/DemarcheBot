"""Évaluation : lance un niveau sur le jeu de test et recalcule chaque chiffre du rapport.

  python eval.py run --level 0              # 1 essai par cas
  python eval.py run --level 2 --trials 3   # 3 essais pour pass^3
  python eval.py report                     # tableau par niveau + cas améliorés/dégradés

Format d'un cas (data/testset.jsonl) :
  {"id": "D01", "type": "documents|multi|sans_reponse|ambigu",
   "question": "...", "expected": "réponse attendue en clair",
   "must_contain": [["carte", "cni"], ["déclaration de perte"]],   # chaque groupe : au moins un mot
   "fiches": ["F1341"]}                                            # fiches contenant la réponse
"""
import argparse
import csv
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

import config
from src.bm25 import normalize

FIELDS = ["date", "level", "case_id", "type", "trial", "seed", "correct", "abstained",
          "asked_clarification", "recall_at_k", "citations_ok", "prompt_tokens",
          "completion_tokens", "latency_s", "answer"]

ABSTAIN_RE = re.compile(r"je ne sais pas")
CLARIF_RE = re.compile(r"\?|preciser|precisez|pourriez-vous|pouvez-vous m'indiquer")


def load_testset():
    with open(config.TESTSET_FILE, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def grade(case: dict, res: dict) -> dict:
    ans = normalize(res["text"])
    abstained = bool(ABSTAIN_RE.search(ans))
    clarif = bool(CLARIF_RE.search(ans)) and not abstained
    t = case["type"]
    if t == "sans_reponse":
        correct = abstained
    elif t == "ambigu":
        correct = clarif
    else:
        groups = case.get("must_contain", [])
        correct = (not abstained) and all(
            any(normalize(w) in ans for w in g) for g in groups)

    # Recall@k : au moins une fiche attendue parmi les passages récupérés
    recall = ""
    if case.get("fiches") and res.get("retrieved_fiches") is not None:
        recall = int(any(f in res["retrieved_fiches"] for f in case["fiches"]))

    # Citations : chaque [n] existe, et au moins une renvoie à une fiche attendue
    cit = ""
    retrieved = res.get("retrieved_fiches")
    if retrieved:
        nums = [int(n) for n in re.findall(r"\[(\d+)\]", res["text"])]
        if nums:
            valid = all(1 <= n <= len(retrieved) for n in nums)
            good = (not case.get("fiches")) or any(
                retrieved[n - 1] in case["fiches"] for n in nums if 1 <= n <= len(retrieved))
            cit = int(valid and good)
        elif t in ("documents", "multi"):
            cit = 0
    return {"correct": int(correct), "abstained": int(abstained),
            "asked_clarification": int(clarif), "recall_at_k": recall, "citations_ok": cit}


def get_level(level: str):
    from src import levels
    if level == "0":
        return levels.level0
    if level == "1":
        return levels.Level1()
    if level == "2":
        from src.agent import Agent
        return Agent(auto_confirm=False)
    if level == "3b":  # niveau 1 (RAG) + reranking : un seul changement, la recherche
        from src import levels
        from src.retrieval import HybridRetriever
        return levels.Level1(HybridRetriever(rerank=True))
    if level == "3a":  # même agent, outils découverts et appelés via le serveur MCP
        from src.agent import Agent
        return Agent(auto_confirm=False, via_mcp=True)
    raise SystemExit(f"niveau inconnu : {level}")


def run(level: str, trials: int, only: str | None):
    answer = get_level(level)
    cases = load_testset()
    if only:
        cases = [c for c in cases if c["id"] in only.split(",")]
    config.RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not config.RESULTS_CSV.exists()
    # Reprise : on ne refait pas un essai déjà enregistré pour ce niveau
    deja = set()
    if not new:
        with open(config.RESULTS_CSV, encoding="utf-8") as f0:
            deja = {(r["case_id"], r["trial"]) for r in csv.DictReader(f0) if r["level"] == level}
    with open(config.RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for case in cases:
            for trial in range(trials):
                if (case["id"], str(trial)) in deja:
                    print(f"[N{level}] {case['id']} essai {trial}: déjà fait, ignoré")
                    continue
                seed = config.SEED + trial
                try:
                    res = answer(case["question"], seed=seed)
                except Exception as e:  # délai dépassé, Ollama arrêté... : on note l'échec et on continue
                    res = {"text": f"ERREUR : {type(e).__name__} {e}"[:500], "prompt_tokens": 0,
                           "completion_tokens": 0, "latency_s": 0, "retrieved_fiches": None}
                    print(f"[N{level}] {case['id']} essai {trial}: ERREUR {type(e).__name__}")
                g = grade(case, res)
                if res["text"].startswith("ERREUR"):
                    g["correct"] = 0
                row = {"date": datetime.now().isoformat(timespec="seconds"), "level": level,
                       "case_id": case["id"], "type": case["type"], "trial": trial, "seed": seed,
                       **g, "prompt_tokens": res["prompt_tokens"],
                       "completion_tokens": res["completion_tokens"],
                       "latency_s": res["latency_s"], "answer": res["text"][:2000]}
                w.writerow(row)
                f.flush()
                if res.get("trace") is not None:  # niveaux 2+ : on garde les appels d'outils
                    with open(config.RESULTS_CSV.parent / "traces.jsonl", "a", encoding="utf-8") as t:
                        t.write(json.dumps({"date": row["date"], "level": level,
                                            "case_id": case["id"], "trial": trial,
                                            "trace": res["trace"]}, ensure_ascii=False) + "\n")
                print(f"[N{level}] {case['id']} essai {trial}: correct={g['correct']}")


def report():
    with open(config.RESULTS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_level: dict[str, list[dict]] = {}
    for r in rows:
        by_level.setdefault(r["level"], []).append(r)

    def mean(vals):
        vals = [float(v) for v in vals if v != ""]
        return f"{100 * statistics.mean(vals):.1f} %" if vals else "—"

    print(f"{'Niv.':<5}{'Exact.':>9}{'Recall@5':>10}{'Citations':>11}{'Abstention':>12}"
          f"{'pass^3':>9}{'Tokens':>8}{'Lat. méd.':>11}")
    per_case = {}
    for lvl in sorted(by_level):
        rs = by_level[lvl]
        abst = [r["correct"] for r in rs if r["type"] == "sans_reponse"]
        # pass^3 : cas multi-étapes réussis aux 3 essais
        multi: dict[str, list[int]] = {}
        for r in rs:
            if r["type"] == "multi":
                multi.setdefault(r["case_id"], []).append(int(r["correct"]))
        p3 = [int(len(v) >= 3 and all(v[:3])) for v in multi.values() if len(v) >= 3]
        tokens = statistics.mean(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in rs)
        lat = statistics.median(float(r["latency_s"]) for r in rs)
        print(f"N{lvl:<4}{mean(r['correct'] for r in rs):>9}{mean(r['recall_at_k'] for r in rs):>10}"
              f"{mean(r['citations_ok'] for r in rs):>11}{mean(abst):>12}"
              f"{(mean(p3) if p3 else '—'):>9}{tokens:>8.0f}{lat:>10.1f}s")
        # premier essai de chaque cas, pour la comparaison cas par cas
        per_case[lvl] = {r["case_id"]: int(r["correct"]) for r in rs if r["trial"] == "0"}

    lvls = sorted(per_case)
    print("\nComparaison cas par cas (essai 0) :")
    for a, b in zip(lvls, lvls[1:]):
        common = per_case[a].keys() & per_case[b].keys()
        up = sorted(c for c in common if per_case[b][c] > per_case[a][c])
        down = sorted(c for c in common if per_case[b][c] < per_case[a][c])
        print(f"  N{a} -> N{b} : {len(up)} améliorés {up}, {len(down)} dégradés {down}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--level", required=True)
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--only", help="ids de cas séparés par des virgules")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.level, args.trials, args.only)
    else:
        report()
