"""Étape 8 : les métadonnées vont dans PostgreSQL, le fichier reste dans storage/."""
import psycopg
from psycopg.rows import dict_row

from src.config import DATABASE_URL, INIT_SQL
from src.document_management.metadata import DocumentMetadata

COLUMNS = ("document_id, original_filename, title, category, subcategory, department, "
           "document_type, version, document_date, file_type, file_size, file_hash, "
           "storage_path, category_source, status, uploaded_at, updated_at, chunk_count, index_error")

# Colonnes modifiables via la correction manuelle
UPDATABLE = {"title", "category", "subcategory", "department", "document_type",
             "version", "document_date", "category_source"}


def connect():
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def init_db() -> None:
    """Crée l'extension et la table si elles n'existent pas (idempotent)."""
    with connect() as conn:
        conn.execute(INIT_SQL.read_text(encoding="utf-8"))


def _clean(row: dict | None) -> dict | None:
    if row is None:
        return None
    row = dict(row)
    row["document_id"] = str(row["document_id"])
    row["file_hash"] = row["file_hash"].strip()
    return row


def find_by_hash(file_hash: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(f"SELECT {COLUMNS} FROM documents WHERE file_hash = %s",
                           (file_hash,)).fetchone()
    return _clean(row)


def insert_document(m: DocumentMetadata) -> dict:
    with connect() as conn:
        row = conn.execute(
            f"""INSERT INTO documents
                (document_id, original_filename, title, category, subcategory, department,
                 document_type, version, document_date, file_type, file_size, file_hash,
                 storage_path, category_source, status, uploaded_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {COLUMNS}""",
            (m.document_id, m.original_filename, m.title, m.category, m.subcategory,
             m.department, m.document_type, m.version, m.document_date, m.file_type,
             m.file_size, m.file_hash, m.storage_path, m.category_source, m.status,
             m.uploaded_at),
        ).fetchone()
    return _clean(row)


def get_document(document_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(f"SELECT {COLUMNS} FROM documents WHERE document_id = %s",
                           (document_id,)).fetchone()
    return _clean(row)


def list_documents(category: str | None = None, status: str | None = None) -> list[dict]:
    query, params = f"SELECT {COLUMNS} FROM documents WHERE true", []
    if category:
        query += " AND category = %s"
        params.append(category)
    if status:
        query += " AND status = %s"
        params.append(status)
    query += " ORDER BY uploaded_at DESC"
    with connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_clean(r) for r in rows]


def update_document(document_id: str, fields: dict) -> dict | None:
    """Correction manuelle. Seules les colonnes de UPDATABLE sont acceptées."""
    fields = {k: v for k, v in fields.items() if k in UPDATABLE}
    sets = ", ".join(f"{k} = %s" for k in fields)
    with connect() as conn:
        row = conn.execute(
            f"UPDATE documents SET {sets}, updated_at = now() WHERE document_id = %s RETURNING {COLUMNS}",
            (*fields.values(), document_id),
        ).fetchone()
    return _clean(row)


def delete_document(document_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(f"DELETE FROM documents WHERE document_id = %s RETURNING {COLUMNS}",
                           (document_id,)).fetchone()
    return _clean(row)


def set_index_status(document_id: str, status: str, chunk_count: int | None = None,
                     error: str | None = None) -> dict | None:
    """Met à jour l'état d'indexation (processing / indexed / failed). None si le document n'existe plus."""
    with connect() as conn:
        row = conn.execute(
            f"""UPDATE documents SET status = %s, chunk_count = %s, index_error = %s, updated_at = now()
                WHERE document_id = %s RETURNING {COLUMNS}""",
            (status, chunk_count, error, document_id)).fetchone()
    return _clean(row)
