"""Étape 7 : relie le document enregistré (phase 1) à l'index vectoriel (phase 2).

    stored -> processing -> indexed          (tout s'est bien passé)
                         -> failed           (erreur : la raison est dans documents.index_error)

Les fonctions ne lèvent jamais d'exception à l'appelant : elles sont lancées en tâche de fond après l'upload,
et une erreur d'indexation ne doit pas faire échouer l'upload. L'état est lisible avec GET /documents/{id}."""
import logging
from functools import lru_cache

from src.config import STORAGE_DIR
from src.document_management import db
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import SUPPORTED_FORMATS, build_chunks

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    return VectorStore()


def index_document(document_id: str, store: VectorStore | None = None, embedder=None) -> dict | None:
    """Extrait, découpe, vectorise et indexe un document. Renvoie la ligne PostgreSQL à jour (None si inconnu)."""
    row = db.get_document(document_id)
    if not row:
        return None
    store = store or get_store()
    suffix = "." + row["file_type"].lower()
    if suffix not in SUPPORTED_FORMATS:
        return db.set_index_status(document_id, "failed", error=f"Format {row['file_type']} non indexable "
                                   f"(PDF et XLSX seulement).")
    db.set_index_status(document_id, "processing")
    try:
        store.delete_document(document_id)                         # réindexation propre : pas d'anciens segments
        chunks = build_chunks(STORAGE_DIR / row["storage_path"], document_id, row["title"])
        if not chunks:
            raise ValueError("Aucun texte extrait du document (PDF scanné ?).")
        n = store.add_chunks(chunks, embedder=embedder, category=row["category"])
    except Exception as exc:                                       # Ollama arrêté, PDF illisible, modèle différent...
        log.exception("Indexation échouée pour %s", document_id)
        try:
            store.delete_document(document_id)                     # pas de segments à moitié écrits
        except Exception:
            log.exception("Nettoyage de l'index impossible pour %s", document_id)
        return db.set_index_status(document_id, "failed", error=f"{type(exc).__name__}: {exc}"[:1000])
    updated = db.set_index_status(document_id, "indexed", chunk_count=n)
    if updated is None:                                            # supprimé pendant l'indexation
        store.delete_document(document_id)
    return updated


def remove_from_index(document_id: str, store: VectorStore | None = None) -> None:
    """À appeler quand un document est supprimé. Peut lever une exception : l'appelant doit alors tout arrêter."""
    (store or get_store()).delete_document(document_id)


def sync_after_update(document_id: str, fields: dict, store: VectorStore | None = None, embedder=None) -> None:
    """Après un PATCH : garde l'index cohérent avec PostgreSQL (sans effet si le document n'est pas indexé).
    - titre modifié   -> réindexation (le titre est dans les citations et dans le texte vectorisé)
    - catégorie seule -> simple mise à jour des métadonnées, pas de nouveau calcul de vecteurs."""
    row = db.get_document(document_id)
    if not row or row["status"] != "indexed":
        return
    if "title" in fields:
        index_document(document_id, store, embedder)
    elif "category" in fields:
        try:
            (store or get_store()).update_category(document_id, fields["category"])
        except Exception:
            log.exception("Mise à jour de la catégorie dans l'index impossible pour %s", document_id)
