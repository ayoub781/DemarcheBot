"""Niveau 2 : agent outillé, boucle écrite sans framework.

Le LLM reçoit la question et la description des outils. À chaque tour, soit il demande
un ou plusieurs outils (on les exécute et on lui renvoie les résultats), soit il écrit
sa réponse finale. Toute action irréversible demande la confirmation de l'utilisateur.

Usage : python -m src.agent "Ma question"
"""
import json
import re
import sys

import config
from src.llm import chat
from src.retrieval import HybridRetriever
from src.tools import IRREVERSIBLES, TOOL_SCHEMAS, Boite

MAX_TOURS = 6  # sécurité : un agent qui tourne en rond s'arrête

# Ajout au prompt système commun, comme RAG_INSTRUCTIONS au niveau 1
AGENT_INSTRUCTIONS = """Tu disposes d'outils. Méthode :
- Pour tout fait (montant, délai, condition, document), appelle d'abord chercher_fiches. \
Si la réponse n'y est pas, relance avec d'autres mots. Une question à plusieurs sujets \
demande une recherche par sujet.
- Pour un calcul de date, utilise calculer_delais ; pour un calcul chiffré (salaire \
d'apprenti, gratification, heures, frais), utilise simulateur_eligibilite.
- Si une information indispensable manque (âge, revenus, type de logement...), \
pose une question de précision au lieu de deviner.
- N'appelle creer_checklist que si l'utilisateur demande une checklist.
- Dans ta réponse finale, cite les passages utilisés avec leur numéro, par exemple [2]. \
Si les fiches ne contiennent pas la réponse, réponds « Je ne sais pas. »"""


def extraire_appels(message: dict) -> list[tuple[str, dict]]:
    """Récupère les demandes d'outils du LLM.

    Normalement Ollama les range dans message["tool_calls"]. Un petit modèle les écrit
    parfois dans le texte (<tool_call>{...}</tool_call>) : on les récupère aussi.
    """
    appels = []
    for tc in message.get("tool_calls") or []:
        f = tc.get("function", {})
        args = f.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args or "{}")
        appels.append((f.get("name", ""), args))
    if not appels:
        for bloc in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
                               message.get("content") or "", re.S):
            try:
                d = json.loads(bloc)
                appels.append((d.get("name", ""), d.get("arguments") or {}))
            except json.JSONDecodeError:
                pass
    return appels


class Agent:
    def __init__(self, retriever: HybridRetriever | None = None,
                 auto_confirm: bool | None = None, verbose: bool = False):
        """auto_confirm : None = demander à l'utilisateur au clavier,
        True = toujours accepter, False = toujours refuser (évaluation sans humain)."""
        self.boite = Boite(retriever or HybridRetriever())
        self.auto_confirm = auto_confirm
        self.verbose = verbose

    def confirmer(self, nom: str, args: dict) -> bool:
        if self.auto_confirm is not None:
            return self.auto_confirm
        print(f"\n⚠️  L'assistant veut exécuter « {nom} » avec : "
              f"{json.dumps(args, ensure_ascii=False)}")
        return input("Confirmer ? (o/n) ").strip().lower() in ("o", "oui", "y", "yes")

    def __call__(self, question: str, seed: int = config.SEED) -> dict:
        self.boite.nouvelle_demande()
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT + "\n\n" + AGENT_INSTRUCTIONS},
            {"role": "user", "content": question},
        ]
        total = {"prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0}
        trace = []  # chaque outil appelé, pour l'analyse et la vidéo
        texte = ""

        for tour in range(1, MAX_TOURS + 1):
            out = chat(messages, tools=TOOL_SCHEMAS, seed=seed)
            for k in total:
                total[k] += out[k]
            msg = out["message"]
            appels = extraire_appels(msg)

            if not appels:  # pas d'outil demandé : c'est la réponse finale
                texte = out["text"]
                break

            messages.append({"role": "assistant", "content": msg.get("content", ""),
                             "tool_calls": msg.get("tool_calls") or []})
            for nom, args in appels:
                if nom in IRREVERSIBLES and not self.confirmer(nom, args):
                    resultat = ("L'utilisateur a refusé cette action. Ne la refais pas ; "
                                "réponds sans elle.")
                else:
                    resultat = self.boite.executer(nom, args)
                trace.append({"tour": tour, "outil": nom, "arguments": args,
                              "resultat": resultat[:300]})
                if self.verbose:
                    print(f"\n[tour {tour}] {nom}({json.dumps(args, ensure_ascii=False)})")
                    print("   →", resultat[:300].replace("\n", " "))
                messages.append({"role": "tool", "tool_name": nom, "content": resultat})
        else:
            # MAX_TOURS atteint : un dernier appel sans outils pour obtenir une réponse
            messages.append({"role": "user", "content":
                             "Réponds maintenant avec les informations déjà obtenues."})
            out = chat(messages, seed=seed)
            for k in total:
                total[k] += out[k]
            texte = out["text"]

        vus = self.boite.passages_vus
        return {"text": texte, **total, "latency_s": round(total["latency_s"], 3),
                "retrieved": [p["pid"] for p in vus],
                "retrieved_fiches": [p["fiche_id"] for p in vus],
                "trace": trace, "tours": len({t["tour"] for t in trace}) + 1}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or ("Je quitte un logement vide avec un préavis de 3 mois. "
                                   "Le propriétaire a reçu ma lettre le 5 septembre. "
                                   "Jusqu'à quelle date le préavis court-il ?")
    res = Agent(verbose=True)(q)
    print("\n=== Réponse ===\n" + res["text"])
    print(f"\n-- {res['prompt_tokens']}+{res['completion_tokens']} tokens, "
          f"{res['latency_s']} s, {len(res['trace'])} appel(s) d'outils")
