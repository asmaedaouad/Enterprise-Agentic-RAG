"""Partie online, étape 1 : retrieval = trouver, pour une question, les passages les plus utiles dans l'index.

Version de départ (référence) : recherche vectorielle simple dans Chroma. Elle sert de BASE DE MESURE :
scripts/eval_retrieval.py la note sur les 20 questions d'évaluation, puis on l'améliore en vérifiant que la note monte."""
from src.ingestion.embeddings import Embedder
from src.ingestion.indexing import VectorStore
from src.ingestion.pipeline import get_store

DEFAULT_K = 5


def retrieve(question: str, k: int = DEFAULT_K, category: str | None = None,
             store: VectorStore | None = None, embedder: Embedder | None = None) -> list[dict]:
    """Les k meilleurs segments pour la question, du plus proche au moins proche.
    Chaque segment : text, score (cosinus, 1 = très proche), citation, document_id, title, section, page_start..."""
    question = (question or "").strip()
    if not question:
        raise ValueError("La question est vide.")
    if k < 1:
        raise ValueError("k doit être au moins 1.")
    return (store or get_store()).search(question, embedder=embedder, k=k, category=category)
