"""Étape 7 : relie le document enregistré (phase 1) à l'index vectoriel (phase 2).

    stored -> processing -> indexed          (tout s'est bien passé)
                         -> failed           (erreur : la raison est dans documents.index_error)

La réindexation est sûre : les nouveaux segments sont écrits avec des identifiants
distincts pendant que les anciens restent en place. Les anciens ne sont supprimés
qu'après la réussite de l'écriture et de la mise à jour PostgreSQL. Une erreur
pendant l'extraction, les embeddings ou l'écriture laisse donc l'ancien index intact.

Les fonctions ne lèvent jamais d'exception à l'appelant : elles sont lancées en tâche de fond après l'upload,
et une erreur d'indexation ne doit pas faire échouer l'upload. L'état est lisible avec GET /documents/{id}."""
import logging
import threading
import uuid
from dataclasses import replace
from functools import lru_cache

from src.config import STORAGE_DIR
from src.document_management import db
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import SUPPORTED_FORMATS, build_chunks

log = logging.getLogger(__name__)

# Verrou par document, dans le processus de l'API. Il sérialise les indexations et
# synchronisations concurrentes d'un même document (RLock : sync_after_update peut
# appeler index_document sans se bloquer lui-même).
_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def _document_lock(document_id: str) -> threading.RLock:
    with _locks_guard:
        lock = _locks.get(document_id)
        if lock is None:
            lock = threading.RLock()
            _locks[document_id] = lock
        return lock


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    return VectorStore()


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:1000]


def _mark_failed(document_id: str, error: str, chunk_count: int | None = None) -> dict | None:
    try:
        return db.set_index_status(document_id, "failed", chunk_count=chunk_count, error=error[:1000])
    except Exception:
        log.exception("Impossible de marquer le document %s en échec", document_id)
        return None


def index_document(document_id: str, store: VectorStore | None = None, embedder=None) -> dict | None:
    """Extrait, découpe, vectorise et indexe un document. Renvoie la ligne PostgreSQL à jour (None si inconnu)."""
    with _document_lock(document_id):
        row = db.get_document(document_id)
        if not row:
            return None
        store = store or get_store()
        previous_count = row.get("chunk_count")
        suffix = "." + row["file_type"].lower()
        if suffix not in SUPPORTED_FORMATS:
            return db.set_index_status(document_id, "failed", error=f"Format {row['file_type']} non indexable "
                                       f"(PDF et XLSX seulement).")
        db.set_index_status(document_id, "processing")
        new_ids: list[str] = []
        old_ids: list[str] = []
        try:
            old_ids = store.document_chunk_ids(document_id)
            chunks = build_chunks(STORAGE_DIR / row["storage_path"], document_id, row["title"])
            if not chunks:
                raise ValueError("Aucun texte extrait du document (PDF scanné ?).")
            # Identifiants propres à cette tentative : les anciens segments restent
            # intacts tant que les nouveaux ne sont pas complètement écrits.
            run_id = uuid.uuid4().hex[:16]
            chunks = [replace(chunk, chunk_id=f"{chunk.chunk_id}__{run_id}") for chunk in chunks]
            new_ids = [chunk.chunk_id for chunk in chunks]
            n = store.add_chunks(chunks, embedder=embedder, category=row["category"])
            present = set(store.document_chunk_ids(document_id))
            missing = set(new_ids) - present
            if missing:
                raise RuntimeError(f"{len(missing)} segment(s) absent(s) de l'index après écriture.")
        except Exception as exc:                                       # Ollama arrêté, PDF illisible, Chroma en erreur...
            log.exception("Indexation échouée pour %s", document_id)
            if new_ids:
                try:
                    store.delete_chunks(new_ids)                       # seulement les nouveaux segments
                except Exception:
                    log.exception("Nettoyage des nouveaux segments impossible pour %s", document_id)
            return _mark_failed(document_id, _error_text(exc), chunk_count=previous_count)

        try:
            updated = db.set_index_status(document_id, "indexed", chunk_count=n)
        except Exception as exc:
            log.exception("Mise à jour du statut PostgreSQL impossible pour %s", document_id)
            try:
                store.delete_chunks(new_ids)
            except Exception:
                log.exception("Nettoyage des nouveaux segments impossible pour %s", document_id)
            return _mark_failed(document_id, _error_text(exc), chunk_count=previous_count)

        if updated is None:                                            # supprimé pendant l'indexation
            try:
                store.delete_document(document_id)
            except Exception:
                log.exception("Nettoyage de l'index impossible pour %s", document_id)
            return None

        old_to_delete = [chunk_id for chunk_id in old_ids if chunk_id not in set(new_ids)]
        if old_to_delete:
            try:
                store.delete_chunks(old_to_delete)
            except Exception as exc:
                log.exception("Nettoyage des anciens segments impossible pour %s", document_id)
                # Les nouveaux segments sont complets : on les garde pour que le document
                # reste trouvable, et l'état failed rend le nettoyage visible/retriable.
                return _mark_failed(document_id, f"Nettoyage des anciens segments impossible: {_error_text(exc)}",
                                    chunk_count=n)
        return updated


def remove_from_index(document_id: str, store: VectorStore | None = None) -> None:
    """À appeler quand un document est supprimé. Peut lever une exception : l'appelant doit alors tout arrêter."""
    with _document_lock(document_id):
        (store or get_store()).delete_document(document_id)


def sync_after_update(document_id: str, fields: dict, store: VectorStore | None = None, embedder=None) -> None:
    """Après un PATCH : garde l'index cohérent avec PostgreSQL (sans effet si le document n'est pas indexé).
    - titre modifié   -> réindexation (le titre est dans les citations et dans le texte vectorisé)
    - catégorie seule -> simple mise à jour des métadonnées, pas de nouveau calcul de vecteurs."""
    with _document_lock(document_id):
        row = db.get_document(document_id)
        if not row or row["status"] != "indexed":
            return
        if "title" in fields:
            index_document(document_id, store, embedder)
        elif "category" in fields:
            try:
                (store or get_store()).update_category(document_id, fields["category"])
            except Exception as exc:
                log.exception("Mise à jour de la catégorie dans l'index impossible pour %s", document_id)
                _mark_failed(document_id, f"Mise à jour de la catégorie dans l'index impossible: {_error_text(exc)}",
                             chunk_count=row.get("chunk_count"))
