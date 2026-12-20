import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

# Si DATABASE_URL est vide dans .env, on utilise la valeur de docker-compose.yml
DATABASE_URL = os.getenv("DATABASE_URL") or "postgresql://atlastech:atlastech@localhost:5433/atlastech"

STORAGE_DIR = BASE_DIR / "storage" / "documents"
INIT_SQL = BASE_DIR / "database" / "init.sql"

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024

# --- Phase 2 : embeddings ---
# "ollama" (modèle servi par Ollama, utilisé sur ce projet) ou "sentence-transformers" (modèle chargé dans Python)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND") or "ollama"
OLLAMA_URL = os.getenv("OLLAMA_URL") or "http://localhost:11434"
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL") or "bge-m3"          # vecteurs de 1024 nombres
# utilisé seulement avec sentence-transformers (vecteurs de 384 nombres)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "intfloat/multilingual-e5-small"
# --- Phase 2 : index vectoriel ---
CHROMA_DIR = Path(os.getenv("CHROMA_DIR") or BASE_DIR / "storage" / "chroma")
CHROMA_COLLECTION = "atlastech_chunks"
# --- Phase 3 : indexation automatique après l'upload (mettre AUTO_INDEX=false pour désactiver) ---
AUTO_INDEX = (os.getenv("AUTO_INDEX") or "true").lower() not in ("0", "false", "no")
# --- Partie online, étape 2 : génération (modèle de langage local servi par Ollama) ---
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL") or "mistral:7b"      # mistral-nemo : meilleur mais 7 Go, trop juste en 16 Go de RAM
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX") or 4096)                    # fenêtre du modèle : consignes + 8 passages (~1 000 à 2 500 tokens) + réponse
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS") or 600)               # longueur maximale de la réponse
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT") or 900)                   # secondes : sur CPU, une réponse peut prendre plusieurs minutes
