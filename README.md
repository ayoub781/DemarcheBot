# DémarchesBot

Assistant pour les démarches administratives des étudiants et des alternants, construit en quatre niveaux mesurés avec le même protocole :

| Niveau | Contenu |
|---|---|
| 0 | LLM seul (référence) |
| 1 | RAG : BM25 + embeddings fusionnés par RRF (BM25 et RRF codés sans framework), passages numérotés, citations, « je ne sais pas » |
| 2 | Agent outillé : recherche, simulateur d'éligibilité, calcul de délais, création de checklist (avec confirmation) |
| 3 | Extension : outils exposés par un serveur MCP, puis reranking |

Projet IA générative, DATA&IA App, Dr Issam Falih. Équipe : Ayoub Fettah, Bassel Aleian.

## Données

Fiches pratiques de Service-Public.gouv.fr « Particuliers » : source **Service-Public.gouv.fr / DILA**, Licence Ouverte 2.0.
Téléchargement : https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers
(fichier utilisé : à compléter avec le nom et la date du fichier).

## Tout relancer

```bash
# 1. Prérequis : Python 3.11+, Ollama (https://ollama.com)
ollama pull qwen2.5:7b-instruct
pip install -r requirements.txt

# 2. Données : déposer le XML ou le zip téléchargé dans data/raw/
python -m src.ingest --max-fiches 400

# 3. Essai rapide
python -m src.levels 0 "Comment refaire une carte d'identité perdue ?"
python -m src.levels 1 "Comment refaire une carte d'identité perdue ?"

# 4. Évaluation (chaque essai est ajouté à results/results.csv)
python eval.py run --level 0
python eval.py run --level 1
python eval.py run --level 2 --trials 3
python eval.py report
```

## Structure

```
config.py          modèle, prompt système et paramètres communs à tous les niveaux
src/ingest.py      lecture du XML de la DILA, découpage en passages
src/bm25.py        BM25 et fusion RRF, sans framework
src/retrieval.py   recherche hybride
src/levels.py      niveaux 0 et 1
eval.py            calcule toutes les métriques du rapport depuis results/results.csv
data/testset.jsonl jeu de test (40 cas), écrit avant le niveau 1 puis figé
```

## Usage des assistants IA

À compléter dans le rapport : pour quoi et à quel endroit (code, rédaction).
