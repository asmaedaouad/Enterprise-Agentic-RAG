"""Indexe les documents d'exemple dans un index de DÉMONSTRATION (storage/chroma_demo) et lance des questions.
Usage : python -m scripts.demo_index            (questions prévues)
        python -m scripts.demo_index "ta question"
Ollama doit être lancé (modèle bge-m3 installé)."""
import sys

from src.config import BASE_DIR
from src.ingestion.embeddings import get_embedder
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import build_chunks

DEMO_DIR = BASE_DIR / "storage" / "chroma_demo"
FOLDER_CATEGORY = {"hr": "HR", "it": "IT", "finance": "Finance", "projects": "Projects"}
EXCEL_CATEGORY = {"employees": "HR", "projects": "Projects", "tasks": "Projects"}
QUESTIONS = ["How many days of annual leave do I get?",
             "Combien de jours de congés ai-je ?",
             "How long must my password be?",
             "Why is the Client Portal Renewal project Red?"]


def index_all(store: VectorStore) -> None:
    sources = sorted(BASE_DIR.glob("data/documents/**/*.pdf")) + sorted(BASE_DIR.glob("data/structured_data/*.xlsx"))
    for path in sources:
        category = (EXCEL_CATEGORY.get(path.stem, "General") if path.suffix == ".xlsx"
                    else FOLDER_CATEGORY.get(path.parent.name, "General"))
        store.delete_document(path.stem)                       # réindexation propre
        chunks = build_chunks(path, document_id=path.stem, title=path.stem)
        print(f"  {path.name:38} {category:9} {store.add_chunks(chunks, category=category):3} segments")


if __name__ == "__main__":
    store = VectorStore(path=DEMO_DIR, collection="demo")
    print("Indexation (le premier lancement charge le modèle dans Ollama, c'est plus lent)...")
    index_all(store)
    print(f"\n{store.count()} segments dans l'index de démonstration.\n")
    for question in (sys.argv[1:] and [" ".join(sys.argv[1:])]) or QUESTIONS:
        print(f"Question : {question}")
        for hit in store.search(question, get_embedder(), k=3):
            print(f"   {hit['score']:.2f}  {hit['citation']}\n          {hit['text'][:90].replace(chr(10), ' ')}...")
        print()
