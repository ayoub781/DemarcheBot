"""Lecture des fiches Service-Public (DILA) et découpage en passages.

Entrée : data/raw/ contenant le XML ou le zip téléchargé sur data.gouv.fr.
Sortie : data/passages.jsonl, une ligne par passage :
  {"pid", "fiche_id", "titre", "section", "url", "text"}

Source : Service-Public.gouv.fr / DILA, Licence Ouverte 2.0.

Usage : python -m src.ingest [--max-fiches 400]
"""
import argparse
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import config

# Sélection des fiches utiles à un étudiant ou un alternant :
# on garde une fiche si son titre, son résumé ou son fil d'Ariane contient un de ces mots.
MOTS_ETUDIANT = [
    "etudiant", "etudes", "apprenti", "apprentissage", "alternance", "stage", "stagiaire",
    "bourse", "jeune", "aide au logement", "apl", "allocation de logement", "location",
    "locataire", "bail", "depot de garantie", "colocation", "caution", "visale",
    "carte d'identite", "passeport", "permis de conduire", "titre de sejour",
    "job", "contrat de travail", "cdd", "salaire", "prime d'activite", "rsa",
    "securite sociale", "carte vitale", "complementaire sante", "medecin traitant",
    "impot sur le revenu", "declaration de revenus", "rattachement", "compte bancaire",
    "demenagement", "changement d'adresse", "service civique", "erasmus", "parcoursup",
]
THEMES_EXCLUS = {"N31931"}   # associations : hors sujet
MAX_PASSAGE_CHARS = 1500


def local(tag: str) -> str:
    """Retire l'espace de noms : {ns}title -> title."""
    return tag.rsplit("}", 1)[-1]


SKIP = {"TitreRiche", "Condition", "Source"}   # doublons du titre et métadonnées


def _texts(el):
    if local(el.tag) in SKIP:
        return
    if el.text:
        yield el.text
    for c in el:
        yield from _texts(c)
        if c.tail:
            yield c.tail


def text_of(el) -> str:
    """Texte d'un élément, avec un espace entre les éléments (sinon « ansMoins »)."""
    t = " ".join(x.strip() for x in _texts(el) if x and x.strip())
    t = re.sub(r"\s+([,.;:)])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def strip_accents(s: str) -> str:
    from src.bm25 import normalize
    return normalize(s)


def iter_xml_sources(raw_dir: Path):
    """Produit des (nom, bytes) pour chaque fichier XML trouvé, dans un zip ou non."""
    for path in sorted(raw_dir.iterdir()):
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if name.endswith(".xml"):
                        yield name, z.read(name)
        elif path.suffix == ".xml":
            yield path.name, path.read_bytes()


def iter_publications(raw_dir: Path):
    """Produit chaque élément <Publication>, que le flux soit un gros XML ou un XML par fiche."""
    for name, blob in iter_xml_sources(raw_dir):
        try:
            for _, el in ET.iterparse(io.BytesIO(blob), events=("end",)):
                if local(el.tag) == "Publication":
                    yield el
                    el.clear()
        except ET.ParseError as e:
            print(f"[ingest] XML illisible ignoré : {name} ({e})")


def find_first(el, name):
    for child in el.iter():
        if local(child.tag) == name:
            return child
    return None


def sections_of(pub) -> list[tuple[str, str]]:
    """Découpe une fiche en (titre de section, texte).

    - l'introduction (et le résumé dc:description) forme une section ;
    - chaque <Chapitre> directement sous un <Texte> forme une section, préfixée par
      le titre de sa <Situation> (« En France », « À l'étranger »...) s'il y en a une.
    Les sous-chapitres restent dans leur chapitre : pas de texte en double.
    """
    out = []
    desc = find_first(pub, "description")
    intro = next((c for c in pub if local(c.tag) == "Introduction"), None)
    head = " ".join(text_of(x) for x in (desc, intro) if x is not None)
    if head:
        out.append(("Introduction", head))

    parent = {c: p for p in pub.iter() for c in p}

    def situation_of(el):
        while el in parent:
            el = parent[el]
            if local(el.tag) == "Situation":
                t = next((c for c in el if local(c.tag) == "Titre"), None)
                return text_of(t) if t is not None else ""
        return ""

    for el in pub.iter():
        if local(el.tag) != "Chapitre" or local(parent.get(el, el).tag) != "Texte":
            continue
        titre_el = next((c for c in el if local(c.tag) == "Titre"), None)
        titre = text_of(titre_el) if titre_el is not None else ""
        corps = " ".join(text_of(c) for c in el if local(c.tag) != "Titre")
        sit = situation_of(el)
        section = f"{sit} > {titre}" if sit and titre else (sit or titre or "Texte")
        if len(corps) > 60:
            out.append((section, corps))
    return out


def split_long(text: str, max_chars: int = MAX_PASSAGE_CHARS) -> list[str]:
    """Coupe un texte trop long en morceaux, sur les fins de phrase."""
    if len(text) <= max_chars:
        return [text]
    phrases = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for p in phrases:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur.strip())
            cur = ""
        cur += p + " "
    if cur.strip():
        chunks.append(cur.strip())
    # secours : un morceau encore trop long (pas de ponctuation) est coupé net
    out = []
    for c in chunks:
        out.extend(c[i:i + max_chars] for i in range(0, len(c), max_chars))
    return out


def main(max_fiches: int):
    raw = config.RAW_XML_DIR
    if not raw.exists() or not any(raw.iterdir()):
        raise SystemExit(f"Déposez le XML ou le zip de la DILA dans {raw}")

    passages, candidats = [], []
    seen = set()
    for pub in iter_publications(raw):
        fid = pub.get("ID", "")
        if not fid.startswith("F") or fid in seen:   # F = fiches pratiques
            continue
        title_el = find_first(pub, "title")
        titre = text_of(title_el) if title_el is not None else fid
        theme = find_first(pub, "Theme")
        if theme is not None and theme.get("ID") in THEMES_EXCLUS:
            continue
        desc_el = find_first(pub, "description")
        ariane_el = find_first(pub, "FilDAriane")
        cle = strip_accents(" ".join(text_of(x) for x in (title_el, desc_el, ariane_el)
                                     if x is not None))
        score = sum(bool(re.search(rf"\b{re.escape(m)}\b", cle)) for m in MOTS_ETUDIANT)
        if score == 0:
            continue
        seen.add(fid)
        fiche_passages = []
        url = pub.get("spUrl") or f"https://www.service-public.gouv.fr/particuliers/vosdroits/{fid}"
        for section, corps in sections_of(pub):
            for j, chunk in enumerate(split_long(corps)):
                fiche_passages.append({
                    "pid": f"{fid}#{len(fiche_passages)}",
                    "fiche_id": fid,
                    "titre": titre,
                    "section": section,
                    "url": url,
                    "text": chunk,
                })
        candidats.append((score, fid, fiche_passages))

    # On garde les fiches les plus pertinentes (plus de mots-clés), puis par identifiant
    candidats.sort(key=lambda c: (-c[0], c[1]))
    for _, _, fp in candidats[:max_fiches]:
        passages.extend(fp)
    fiches_gardees = min(len(candidats), max_fiches)

    config.PASSAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.PASSAGES_FILE, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{fiches_gardees} fiches, {len(passages)} passages -> {config.PASSAGES_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-fiches", type=int, default=400)
    main(ap.parse_args().max_fiches)
