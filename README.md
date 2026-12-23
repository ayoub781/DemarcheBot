# DémarchesBot

Assistant pour les démarches administratives des étudiants et des alternants (logement, aides, papiers, travail, études), construit en quatre niveaux mesurés avec le même protocole sur les mêmes 40 questions.

Projet IA générative — DATA&IA App — Dr Issam Falih. Équipe : **Ayoub Fettah, Bassel Aleian**.

## Résultats

| Niveau | Exactitude (`eval.py`) | Exactitude (relecture humaine) | Recall@5 | Citations | pass^3 | Tokens / demande | Latence médiane |
|---|---|---|---|---|---|---|---|
| N0 : LLM seul | 20,0 % | 25 % | — | — | — | 294 | 23 s |
| N1 : RAG hybride | 62,5 % | 72,5 % | 100 % | 78,8 % | — | 1 712 | 74 s |
| N2 : agent outillé | 60,0 % | 65 % | 70,4 % | 45,9 % | 40 % | 2 997 | 188 s |
| N3a : agent, outils via MCP | 60,0 % | 65 % | 70,4 % | 48,6 % | 40 % | 2 996 | 110 s |
| N3b : RAG + reranking | **75,0 %** | **82,5 %** | 97,1 % | 78,1 % | — | 1 985 | 157 s |

- Le RAG apporte le plus gros gain : le modèle lit les fiches au lieu d'inventer.
- Le reranking (N3b) améliore 5 cas du RAG sans en dégrader aucun : c'est le meilleur niveau.
- L'agent (N2) gagne sur les calculs confiés à un outil et sur les questions ambiguës, mais perd sur les questions factuelles simples et n'enchaîne jamais deux outils (modèle 7B).
- MCP (N3a) donne exactement les mêmes notes que N2 sur les 60 essais : il change l'architecture, pas le comportement (surcoût mesuré : ~22 ms par appel d'outil).
- Latences mesurées sur un portable sans GPU : elles varient fortement avec la charge de la machine et ne sont comparables qu'à conditions identiques.

Le détail (5 erreurs commentées par niveau, limites, usage des assistants IA) est dans le rapport.

## Les niveaux

| Niveau | Ce qui change (un seul changement à la fois) | Code |
|---|---|---|
| 0 | LLM seul, prompt système commun | `src/levels.py` (`level0`) |
| 1 | + recherche hybride : BM25 et fusion RRF codés sans framework, embeddings `multilingual-e5-small` ; passages numérotés, citations `[n]`, « Je ne sais pas » | `src/bm25.py`, `src/retrieval.py`, `src/levels.py` (`Level1`) |
| 2 | + agent : boucle écrite sans framework (6 tours max), 4 outils (`chercher_fiches`, `calculer_delais`, `simulateur_eligibilite`, `creer_checklist`), confirmation obligatoire avant l'action irréversible | `src/tools.py`, `src/agent.py` |
| 3a | outils exposés par un serveur MCP (stdio), découverts et appelés par l'agent client | `src/mcp_server.py`, `src/mcp_client.py` |
| 3b | RAG du niveau 1 + reranking des 20 meilleurs candidats par un cross-encoder | `src/retrieval.py` (`rerank=True`) |

Même modèle, même prompt système et même température pour tous les niveaux (`config.py`).

## Données

Fiches pratiques Service-Public.gouv.fr « Particuliers » : source **Service-Public.gouv.fr / DILA**, **Licence Ouverte 2.0**.
Téléchargement : https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers
Fichier utilisé : `vosdroits-latest.zip`. Sélection de 400 fiches utiles aux étudiants, découpées en 4 769 passages (un par chapitre, préfixé par sa situation, 1 500 caractères maximum) : `data/passages.jsonl`.

Jeu de test : 40 cas écrits avant le niveau 1 (20 réponses dans les documents, 10 multi-étapes, 5 sans réponse, 5 ambigus) : `data/testset.jsonl`.

## Modèles (tous locaux, coût API : 0 €)

| Rôle | Modèle | Licence |
|---|---|---|
| LLM | `qwen2.5:7b-instruct` via [Ollama](https://ollama.com) | Apache 2.0 |
| Embeddings | `intfloat/multilingual-e5-small` | MIT |
| Reranking (N3b) | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Apache 2.0 |

## Tout relancer

Prérequis : Python 3.11+, [Ollama](https://ollama.com), aucun GPU nécessaire.

```bash
# 1. Installation
ollama pull qwen2.5:7b-instruct
python -m venv .venv
.venv\Scripts\activate            # Windows (Mac/Linux : source .venv/bin/activate)
pip install -r requirements.txt

# 2. Données (passages.jsonl est déjà fourni ; pour le régénérer, déposer le zip dans data/raw/)
python -m src.ingest --max-fiches 400

# 3. Essayer chaque niveau sur une question
python -m src.levels 0 "Combien coûte le renouvellement d'une carte d'identité perdue ?"
python -m src.levels 1 "Combien coûte le renouvellement d'une carte d'identité perdue ?"
python -m src.agent "Je quitte un logement vide avec un préavis de 3 mois reçu le 5 septembre. Jusqu'à quand ?"
python -m src.agent --mcp "Combien d'heures par an un étudiant étranger peut-il travailler ?"
python -m src.levels 3b "Combien coûte le renouvellement d'une carte d'identité perdue ?"

# 4. Serveur MCP : découverte des outils et coût d'un appel
python -m src.mcp_client

# 5. Évaluation (chaque essai s'ajoute à results/results.csv, avec sa graine et sa date)
python eval.py run --level 0
python eval.py run --level 1
python eval.py run --level 2 --trials 3 --only M01,M02,M03,M04,M05,M06,M07,M08,M09,M10
python eval.py run --level 2 --only D01,D02,...,A05      # les 30 autres cas, 1 essai
python eval.py run --level 3a --trials 3 --only M01,...,M10
python eval.py run --level 3a --only D01,...,A05
python eval.py run --level 3b
python eval.py report                                     # recalcule chaque chiffre du tableau
```

`eval.py run` reprend là où il s'était arrêté (un essai déjà enregistré n'est pas refait). Une erreur (délai dépassé…) est enregistrée comme un échec et la mesure continue. Les appels d'outils des niveaux 2 et 3a sont gardés dans `results/traces.jsonl`.

## Structure

```
config.py            modèle, prompt système, paramètres communs à tous les niveaux
eval.py              évaluation : run (pose les questions, note, écrit results.csv) et report (tableau)
src/llm.py           appel à Ollama, mesure des tokens et de la latence
src/ingest.py        lecture du XML de la DILA, découpage en passages
src/bm25.py          BM25 et fusion RRF, sans framework
src/retrieval.py     recherche hybride (+ reranking au niveau 3b)
src/levels.py        niveaux 0, 1 et 3b
src/tools.py         les 4 outils de l'agent et leur description pour le LLM
src/agent.py         niveau 2 : boucle d'agent ; option --mcp pour le niveau 3a
src/mcp_server.py    niveau 3a : serveur MCP exposant les 4 outils
src/mcp_client.py    niveau 3a : client MCP utilisé par l'agent
data/                passages.jsonl, testset.jsonl (le zip brut n'est pas versionné)
results/             results.csv (une ligne par essai), traces.jsonl
```

## Limites

Jeu de test de 40 cas écrit par l'équipe ; notation automatique par mots-clés (faux positifs et faux négatifs corrigés par une relecture humaine, détaillée dans le rapport) ; un seul essai par cas hors pass^3 ; un seul modèle (Qwen 2.5 7B) sur CPU ; latences dépendantes de la charge de la machine ; barèmes du simulateur choisis après avoir vu les erreurs du jeu de test.

## Usage des assistants IA

Claude a été utilisé pour rédiger une première version du code et du jeu de test et pour préparer le rapport afin que celui ci se fasse beaucoup plus rapidement(les analyses et resultats étant tout de meme les notres). L'équipe a relu, testé, lancé toutes les mesures et validé chaque étape. Le détail figure dans le rapport.
