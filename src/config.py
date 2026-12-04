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
