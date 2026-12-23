"""Niveau 3a : les 4 outils de l'agent exposés par un serveur MCP (transport stdio).

N'importe quel client MCP peut s'y brancher : notre agent (src/agent.py --mcp),
l'inspecteur MCP officiel, Claude Desktop...

Lancement manuel (le serveur attend alors des messages sur son entrée standard) :
    python -m src.mcp_server

Attention : sur stdio, la sortie standard est réservée au protocole. Rien ne doit
y être écrit avec print() ; les journaux vont sur la sortie d'erreur.

Les descriptions sont reprises de TOOL_SCHEMAS (niveau 2) pour que le LLM lise
exactement le même mode d'emploi : seul le chemin d'appel change.
"""
import json
from typing import Annotated, Literal

from pydantic import Field
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from src import tools

DESCRIPTIONS = {s["function"]["name"]: s["function"]["description"] for s in tools.TOOL_SCHEMAS}

serveur = MCPServer(
    "demarchesbot",
    instructions="Outils pour les démarches administratives des étudiants et alternants "
                 "(fiches Service-Public.gouv.fr / DILA, Licence Ouverte 2.0).",
)

_retriever = None


def _texte(nom, fonction, **kwargs) -> str:
    """Exécute un outil et renvoie du texte, une erreur aussi (comme Boite.executer au niveau 2)."""
    try:
        return json.dumps(fonction(**kwargs), ensure_ascii=False)
    except Exception as e:
        return f"Erreur dans {nom} : {e}"


def retriever():
    """La recherche hybride est chargée au premier appel, puis gardée en mémoire."""
    global _retriever
    if _retriever is None:
        import os
        from src.retrieval import HybridRetriever
        # DEMARCHESBOT_DENSE=0 : BM25 seul (tests rapides sans modèle d'embeddings)
        _retriever = HybridRetriever(use_dense=os.environ.get("DEMARCHESBOT_DENSE", "1") != "0")
    return _retriever


@serveur.tool(description=DESCRIPTIONS["chercher_fiches"],
              annotations=ToolAnnotations(readOnlyHint=True))
def chercher_fiches(
    requete: Annotated[str, Field(description="mots-clés ou question courte")],
) -> str:
    # Le serveur renvoie les passages bruts (JSON) ; c'est le client qui les numérote
    # [1], [2]... pour que la numérotation continue d'une recherche à l'autre.
    passages = retriever().search(requete)
    return json.dumps([{k: p[k] for k in ("pid", "fiche_id", "titre", "section", "url", "text")}
                       for p in passages], ensure_ascii=False)


@serveur.tool(description=DESCRIPTIONS["calculer_delais"],
              annotations=ToolAnnotations(readOnlyHint=True))
def calculer_delais(
    date_debut: Annotated[str, Field(description="date de départ, format AAAA-MM-JJ")],
    mois: Annotated[int, Field(description="nombre de mois à ajouter")] = 0,
    jours: Annotated[int, Field(description="nombre de jours à ajouter")] = 0,
) -> str:
    return _texte("calculer_delais", tools.calculer_delais,
                  date_debut=date_debut, mois=mois, jours=jours)


@serveur.tool(description=DESCRIPTIONS["simulateur_eligibilite"],
              annotations=ToolAnnotations(readOnlyHint=True))
def simulateur_eligibilite(
    aide: Literal["salaire_apprenti", "prime_activite", "gratification_stage",
                  "heures_etudiant_etranger", "frais_etat_des_lieux", "mobili_jeune"],
    age: int | None = None, annee: int | None = None,
    revenu_mensuel: float | None = None, heures: float | None = None,
    heures_par_semaine: float | None = None, semaines: int | None = None,
    surface_m2: float | None = None, montant_facture: float | None = None,
    contrat: Annotated[str | None, Field(description="apprentissage ou professionnalisation")] = None,
) -> str:
    return _texte("simulateur_eligibilite", tools.simulateur_eligibilite,
        aide=aide, age=age, annee=annee, revenu_mensuel=revenu_mensuel, heures=heures,
        heures_par_semaine=heures_par_semaine, semaines=semaines, surface_m2=surface_m2,
        montant_facture=montant_facture, contrat=contrat)


# destructiveHint : le client sait, par le protocole, que cet outil modifie quelque chose
# et doit demander l'accord de l'utilisateur avant de l'appeler.
@serveur.tool(description=DESCRIPTIONS["creer_checklist"],
              annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def creer_checklist(titre: str, etapes: list[str]) -> str:
    return _texte("creer_checklist", tools.creer_checklist, titre=titre, etapes=etapes)


if __name__ == "__main__":
    serveur.run("stdio")
