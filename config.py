"""Configuration commune à tous les niveaux.

Règle du projet : un seul changement à la fois entre deux niveaux.
Le modèle, le prompt système et les paramètres de génération sont donc
partagés par les niveaux 0 à 3.
"""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS_CSV = ROOT / "results" / "results.csv"

RAW_XML_DIR = DATA_DIR / "raw"            # le XML (ou zip) de la DILA est déposé ici
PASSAGES_FILE = DATA_DIR / "passages.jsonl"
TESTSET_FILE = DATA_DIR / "testset.jsonl"
INDEX_DIR = DATA_DIR / "index"

# --- LLM (local, via Ollama : coût API = 0 €) ---
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b-instruct"         # même modèle pour tous les niveaux
TEMPERATURE = 0.2
MAX_TOKENS = 600
SEED = 42
NUM_CTX = 8192          # taille du contexte d'Ollama, fixée pour ne jamais couper le prompt
OLLAMA_TIMEOUT = 900    # secondes d'attente maximum pour un appel (CPU lent + agent)

# --- Recherche (niveau 1 et suivants) ---
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 5            # passages donnés au LLM (Recall@5)
RRF_K = 60           # constante de la fusion RRF
CANDIDATES = 30      # candidats récupérés par BM25 et par les embeddings avant fusion

# --- Niveau 3b : reranking (désactivé aux niveaux 0 à 3a) ---
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilingue, CPU
RERANK_CANDIDATES = 20   # les 20 premiers passages de la fusion RRF sont reclassés

SYSTEM_PROMPT = """Tu es DémarchesBot, un assistant qui aide les étudiants et les alternants \
vivant en France à comprendre leurs démarches administratives.
Règles :
- Réponds en français, de façon claire et concise.
- Si la demande est ambiguë ou qu'il manque une information indispensable \
(revenus, ville, âge...), pose une question de précision au lieu de deviner.
- Si tu ne connais pas la réponse avec certitude, réponds exactement : « Je ne sais pas. » \
puis indique où l'utilisateur peut se renseigner.
- N'invente jamais de montant, de délai ou de document."""

# Ajout au prompt utilisé seulement quand des passages sont fournis (niveaux 1+)
RAG_INSTRUCTIONS = """Réponds uniquement à partir des passages numérotés ci-dessous.
Cite chaque affirmation avec le numéro du passage entre crochets, par exemple [2].
Si les passages ne contiennent pas la réponse, réponds « Je ne sais pas. »"""
