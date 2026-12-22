"""Étapes 1 à 9 : orchestration du workflow d'upload.
Upload -> validation -> doublon -> UUID -> métadonnées -> classification -> stockage -> PostgreSQL -> prêt pour le RAG."""
import logging

from src.config import STORAGE_DIR
from src.document_management import db
from src.document_management.categorization import DEPARTMENTS, classify
from src.document_management.metadata import (build_metadata, compute_hash, extract_preview_text,
                                              new_document_id)
from src.document_management.validation import ValidationError, validate_file

log = logging.getLogger(__name__)


def ensure_storage() -> None:
    (STORAGE_DIR / "originals").mkdir(parents=True, exist_ok=True)


def process_upload(filename: str, data: bytes) -> dict:
    ext = validate_file(filename, data)                                   # 02 validation

    existing = db.find_by_hash(compute_hash(data))                        # 03 doublons
    if existing:
        raise ValidationError(
            f"Ce fichier existe déjà (document_id={existing['document_id']}, "
            f"nom d'origine : {existing['original_filename']}).", 409)

    document_id = new_document_id()                                       # 04 UUID
    text = extract_preview_text(data, ext)
    meta = build_metadata(document_id, filename, ext, data, text)         # 05 métadonnées

    c = classify(meta.original_filename, meta.title, text)                # 06 classification
    meta.category, meta.category_source = c.category, c.category_source
    meta.department, meta.subcategory = c.department, c.subcategory

    ensure_storage()
    path = STORAGE_DIR / meta.storage_path                                # 07 stockage
    path.write_bytes(data)
    try:
        return db.insert_document(meta)                                   # 08 PostgreSQL, status = stored
    except Exception:
        path.unlink(missing_ok=True)   # pas de fichier orphelin si la base échoue
        raise


def correct_document(document_id: str, fields: dict) -> dict | None:
    """Correction manuelle de la classification ou des métadonnées."""
    if "category" in fields:
        fields.setdefault("department", DEPARTMENTS[fields["category"]])
        fields["category_source"] = "manual"
    return db.update_document(document_id, fields)


def remove_document(document_id: str) -> dict | None:
    row = db.delete_document(document_id)
    if row:
        try:
            (STORAGE_DIR / row["storage_path"]).unlink(missing_ok=True)
        except OSError:
            # La ligne PostgreSQL est déjà supprimée : un fichier orphelin ne doit pas
            # faire croire que la suppression du document a échoué.
            log.exception("Suppression du fichier original impossible pour %s", document_id)
    return row
