"""Partie online, étape 1 : retrieval = trouver, pour une question, les passages les plus utiles dans l'index.

Valeurs par défaut choisies d'après la mesure : mode hybride, k = 8. Deux modes :
- "dense"  : recherche par le sens seulement (embedding de la question + similarité cosinus dans Chroma) ;
- "hybrid" : dense + BM25 (mots exacts), fusionnés par RRF. Meilleur sur les identifiants (CR-014-02, INC-2026-0412).
scripts/eval_retrieval.py note chaque mode sur les 20 questions d'évaluation : on garde ce qui fait monter la note."""
from collections.abc import Iterable

from src.ingestion.embeddings import Embedder
from src.ingestion.indexing import VectorStore
from src.ingestion.pipeline import get_store
from src.retrieval.hybrid import hybrid_search
from src.retrieval.query import validate_question

DEFAULT_K = 8          # mesuré sur les 20 questions : k = 8 trouve plus de documents que k = 5 (voir eval_retrieval --compare)
DEFAULT_MODE = "hybrid"   # mesuré : meilleur que « dense » sur toutes les mesures
MODES = ("dense", "hybrid")


def retrieve(question: str, k: int = DEFAULT_K, category: str | None = None, mode: str = DEFAULT_MODE,
             store: VectorStore | None = None, embedder: Embedder | None = None,
             categories: Iterable[str] | None = None) -> list[dict]:
    """Les k meilleurs segments pour la question, du plus pertinent au moins pertinent.

    Chaque segment : text, score (cosinus, 1 = très proche), citation, document_id, title, section, page_start...
    `categories` est la liste blanche de l'utilisateur (ACL) ; `category` reste le filtre demandé
    dans la question et ne peut jamais élargir cette liste. Lève QuestionError (une ValueError)
    si la question est refusée par src/retrieval/query.py."""
    question = validate_question(question)          # étape 0 : refuse une question vide, absurde ou démesurée AVANT l'embedding
    if k < 1:
        raise ValueError("k doit être au moins 1.")
    if mode not in MODES:
        raise ValueError(f"mode inconnu « {mode} » : choisir parmi {MODES}.")
    store = store or get_store()
    if mode == "hybrid":
        return hybrid_search(store, question, embedder=embedder, k=k, category=category,
                             categories=categories)
    return store.search(question, embedder=embedder, k=k, category=category, categories=categories)
