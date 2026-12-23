"""Niveau 2 : les 4 outils de l'agent.

Chaque outil = une fonction Python + sa description JSON pour le LLM (TOOL_SCHEMAS).
Les barèmes du simulateur sont recopiés des fiches Service-Public (source en commentaire).
"""
import calendar
import json
import re
from datetime import date, timedelta
from pathlib import Path

import config

CHECKLIST_DIR = config.ROOT / "outputs" / "checklists"

# Outils qui font une action irréversible : la boucle d'agent demande confirmation avant
IRREVERSIBLES = {"creer_checklist"}

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


def date_fr(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def euros(x: float) -> str:
    return f"{x:,.2f} €".replace(",", " ").replace(".", ",")


# --------------------------------------------------------------------------
# Outil 1 : calculer_delais
# --------------------------------------------------------------------------
def lire_date(texte: str) -> date:
    """Accepte 2026-09-05, 05/09/2026 ou 5/9/2026."""
    texte = texte.strip()
    if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", texte):
        a, mo, j = map(int, m.groups())
    elif m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", texte):
        j, mo, a = map(int, m.groups())
    else:
        raise ValueError(f"date illisible : {texte!r} (format attendu AAAA-MM-JJ)")
    return date(a, mo, j)


def ajouter_mois(d: date, n: int) -> date:
    """Même jour n mois plus tard ; si ce jour n'existe pas (31 → février), dernier jour du mois."""
    m = d.month - 1 + n
    annee, mois = d.year + m // 12, m % 12 + 1
    jour = min(d.day, calendar.monthrange(annee, mois)[1])
    return date(annee, mois, jour)


def calculer_delais(date_debut: str, mois: int = 0, jours: int = 0) -> dict:
    """Date limite = date de départ + mois + jours.

    Règle des fiches (F1168) : un préavis de 3 mois reçu le 5 septembre court
    jusqu'au 5 décembre à minuit, pas jusqu'à la fin du mois.
    """
    debut = lire_date(date_debut)
    fin = ajouter_mois(debut, int(mois)) + timedelta(days=int(jours))
    return {
        "date_debut": debut.isoformat(),
        "delai": f"{mois} mois et {jours} jours",
        "date_limite": fin.isoformat(),
        "date_limite_en_clair": date_fr(fin) + " à minuit",
    }


# --------------------------------------------------------------------------
# Outil 2 : simulateur_eligibilite
# --------------------------------------------------------------------------
SMIC_MENSUEL = 1897.35  # brut, F2918

# Salaire minimum de l'apprenti en % du Smic : [année][tranche d'âge] (F2918)
APPRENTI_POURCENT = {
    1: {"16-17": 27, "18-20": 43, "21-25": 53, "26+": 100},
    2: {"16-17": 39, "18-20": 51, "21-25": 61, "26+": 100},
    3: {"16-17": 55, "18-20": 67, "21-25": 78, "26+": 100},
}


def tranche_age(age: int) -> str:
    if age <= 17:
        return "16-17"  # moins de 16 ans : même rémunération que 16-17 ans (F2918)
    if age <= 20:
        return "18-20"
    if age <= 25:
        return "21-25"
    return "26+"


def simulateur_eligibilite(aide: str, age: int | None = None, annee: int | None = None,
                           revenu_mensuel: float | None = None, heures: float | None = None,
                           heures_par_semaine: float | None = None, semaines: int | None = None,
                           surface_m2: float | None = None, montant_facture: float | None = None,
                           contrat: str | None = None) -> dict:
    """Applique des règles simplifiées tirées des fiches. Renvoie le résultat et sa source."""
    aide = aide.strip().lower()

    if aide == "salaire_apprenti":
        if age is None or annee is None:
            return {"erreur": "il faut l'âge et l'année du contrat (1, 2 ou 3)"}
        annee = min(max(int(annee), 1), 3)
        t = tranche_age(int(age))
        pct = APPRENTI_POURCENT[annee][t]
        res = {"tranche_age": t, "annee": annee, "pourcentage_smic": pct,
               "salaire_minimum_brut": euros(SMIC_MENSUEL * pct / 100), "source": "F2918"}
        if t in ("21-25", "26+"):
            res["remarque"] = "ou le salaire minimum conventionnel s'il est plus élevé"
        return res

    if aide == "prime_activite":
        if age is None or revenu_mensuel is None:
            return {"erreur": "il faut l'âge et le revenu mensuel"}
        seuil = 1162.80  # F33375
        ok_age, ok_rev = int(age) > 18, float(revenu_mensuel) > seuil
        return {"eligible_conditions_de_base": ok_age and ok_rev,
                "condition_age": f"plus de 18 ans : {'oui' if ok_age else 'non'}",
                "condition_revenu": f"revenu mensuel > {euros(seuil)} : {'oui' if ok_rev else 'non'}",
                "remarque": "conditions de base seulement ; montant exact via le simulateur de la Caf",
                "source": "F33375"}

    if aide == "gratification_stage":
        if heures is None:
            return {"erreur": "il faut le nombre d'heures de stage"}
        taux = 4.50  # €/h, F32131
        return {"taux_horaire_minimum": euros(taux), "heures": heures,
                "gratification_minimum": euros(taux * float(heures)), "source": "F32131"}

    if aide == "heures_etudiant_etranger":
        if heures_par_semaine is None or semaines is None:
            return {"erreur": "il faut les heures par semaine et le nombre de semaines"}
        total, plafond = float(heures_par_semaine) * int(semaines), 964  # F2713
        return {"heures_par_an": total, "plafond_sans_autorisation": plafond,
                "depasse_le_plafond": total > plafond,
                "remarque": "au-delà, l'employeur doit obtenir une autorisation de travail",
                "source": "F2713"}

    if aide == "frais_etat_des_lieux":
        if surface_m2 is None or montant_facture is None:
            return {"erreur": "il faut la surface (m²) et le montant facturé par l'agence"}
        moitie = float(montant_facture) / 2
        plafond = float(surface_m2) * 3.03  # €/m², F10696
        part = min(moitie, plafond)
        return {"moitie_des_frais": euros(moitie), "plafond_surface": euros(plafond),
                "part_maximum_locataire": euros(part), "source": "F10696"}

    if aide == "mobili_jeune":
        if age is None:
            return {"erreur": "il faut l'âge"}
        alternant = (contrat or "").lower() in ("apprentissage", "professionnalisation")
        ok = int(age) < 30 and alternant
        return {"eligible_conditions_de_base": ok,
                "conditions": "moins de 30 ans, contrat d'apprentissage ou de professionnalisation "
                              "dans une entreprise privée non agricole",
                "montant": "10 € à 100 € par mois, 1 100 € maximum par année de formation",
                "source": "F33173"}

    return {"erreur": f"aide inconnue : {aide}",
            "aides_connues": ["salaire_apprenti", "prime_activite", "gratification_stage",
                              "heures_etudiant_etranger", "frais_etat_des_lieux", "mobili_jeune"]}


# --------------------------------------------------------------------------
# Outil 3 : creer_checklist (action irréversible : confirmation obligatoire)
# --------------------------------------------------------------------------
def creer_checklist(titre: str, etapes: list[str]) -> dict:
    CHECKLIST_DIR.mkdir(parents=True, exist_ok=True)
    nom = re.sub(r"[^a-z0-9]+", "_", titre.lower()).strip("_")[:60] or "checklist"
    chemin = CHECKLIST_DIR / f"{nom}.md"
    lignes = [f"# {titre}", ""] + [f"- [ ] {e}" for e in etapes]
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return {"fichier_cree": str(chemin.relative_to(config.ROOT)), "nombre_etapes": len(etapes)}


# --------------------------------------------------------------------------
# Outil 4 : chercher_fiches (la recherche du niveau 1)
# --------------------------------------------------------------------------
class Boite:
    """Rassemble les outils. Garde la liste des passages vus pendant une demande,
    pour numéroter les citations [1], [2]... de façon continue d'une recherche à l'autre."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.passages_vus: list[dict] = []

    def nouvelle_demande(self):
        self.passages_vus = []

    def chercher_fiches(self, requete: str) -> str:
        return self.formater_passages(self.retriever.search(requete, k=config.TOP_K))

    def formater_passages(self, resultats: list[dict]) -> str:
        """Numérote les passages [n] en continuant la numérotation de la demande en cours.
        Utilisé aussi au niveau 3a sur les passages renvoyés par le serveur MCP."""
        blocs = []
        for p in resultats:
            if p["pid"] not in [q["pid"] for q in self.passages_vus]:
                self.passages_vus.append(p)
            n = [q["pid"] for q in self.passages_vus].index(p["pid"]) + 1
            blocs.append(f"[{n}] {p['titre']} — {p['section']}\n{p['text']}")
        return "\n\n".join(blocs) or "Aucun passage trouvé."

    def executer(self, nom: str, arguments: dict) -> str:
        """Exécute un outil et renvoie toujours du texte (une erreur aussi, pour que le LLM corrige)."""
        try:
            if nom == "chercher_fiches":
                return self.chercher_fiches(**arguments)
            fonctions = {"calculer_delais": calculer_delais,
                         "simulateur_eligibilite": simulateur_eligibilite,
                         "creer_checklist": creer_checklist}
            if nom not in fonctions:
                return f"Erreur : outil inconnu {nom!r}."
            return json.dumps(fonctions[nom](**arguments), ensure_ascii=False)
        except Exception as e:  # paramètre manquant, date illisible...
            return f"Erreur dans {nom} : {e}"


# --------------------------------------------------------------------------
# Description des outils pour le LLM (format « function calling » d'Ollama)
# --------------------------------------------------------------------------
def _outil(nom, description, proprietes, requis):
    return {"type": "function", "function": {
        "name": nom, "description": description,
        "parameters": {"type": "object", "properties": proprietes, "required": requis}}}


TOOL_SCHEMAS = [
    _outil("chercher_fiches",
           "Cherche dans les fiches officielles Service-Public. Renvoie des passages numérotés "
           "[n] à citer. Utilise-le pour tout fait (montant, délai, condition, document). "
           "Tu peux le rappeler avec d'autres mots si la réponse n'y est pas.",
           {"requete": {"type": "string", "description": "mots-clés ou question courte"}},
           ["requete"]),
    _outil("calculer_delais",
           "Calcule une date limite : date de départ + mois + jours (préavis, délai de restitution...).",
           {"date_debut": {"type": "string", "description": "date de départ, format AAAA-MM-JJ"},
            "mois": {"type": "integer", "description": "nombre de mois à ajouter"},
            "jours": {"type": "integer", "description": "nombre de jours à ajouter"}},
           ["date_debut"]),
    _outil("simulateur_eligibilite",
           "Fait un calcul chiffré à partir des barèmes des fiches. aide = salaire_apprenti "
           "(age, annee), prime_activite (age, revenu_mensuel), gratification_stage (heures), "
           "heures_etudiant_etranger (heures_par_semaine, semaines), frais_etat_des_lieux "
           "(surface_m2, montant_facture), mobili_jeune (age, contrat).",
           {"aide": {"type": "string", "enum": ["salaire_apprenti", "prime_activite",
                                                "gratification_stage", "heures_etudiant_etranger",
                                                "frais_etat_des_lieux", "mobili_jeune"]},
            "age": {"type": "integer"}, "annee": {"type": "integer"},
            "revenu_mensuel": {"type": "number"}, "heures": {"type": "number"},
            "heures_par_semaine": {"type": "number"}, "semaines": {"type": "integer"},
            "surface_m2": {"type": "number"}, "montant_facture": {"type": "number"},
            "contrat": {"type": "string", "description": "apprentissage ou professionnalisation"}},
           ["aide"]),
    _outil("creer_checklist",
           "Crée un fichier de checklist pour une démarche. Action irréversible : "
           "l'utilisateur devra confirmer. Seulement si l'utilisateur demande une checklist.",
           {"titre": {"type": "string"},
            "etapes": {"type": "array", "items": {"type": "string"}}},
           ["titre", "etapes"]),
]
