"""Contrôle de cohérence entre les documents PostgreSQL et les segments Chroma.

Fonction pure (aucune écriture) utilisée par scripts/reconcile_index.py et testable
avec un VectorStore temporaire. Les incohérences critiques rendent ok = False ;
les documents failed/stored sont rapportés pour information.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone


def _as_datetime(value) -> datetime | None:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def build_report(documents: list[dict], store, expected_model: str | None = None,
                 stale_minutes: int = 30, now: datetime | None = None) -> dict:
    """Compare les lignes documents avec tous les segments de l'index Chroma."""
    grabbed = store.collection.get(include=["metadatas"])
    chunk_ids = grabbed.get("ids") or []
    metadatas = grabbed.get("metadatas") or []

    by_document: dict = defaultdict(list)
    model_values: list = []
    for meta in metadatas:
        meta = meta or {}
        by_document[meta.get("document_id")].append(meta)
        model_values.append(meta.get("embedding_model"))

    docs_by_id = {str(row["document_id"]): row for row in documents}
    issues: list[dict] = []
    failed_documents: list[dict] = []
    stored_documents: list[str] = []
    stale_processing: list[str] = []
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    def add_issue(issue_type: str, detail: str, **extra) -> None:
        issues.append({"type": issue_type, "detail": detail, **extra})

    for doc_id, row in docs_by_id.items():
        status = row.get("status")
        chunks = by_document.get(doc_id, [])
        count = len(chunks)

        if status == "indexed":
            if count == 0:
                add_issue("missing_chunks", "Document marqué indexed mais aucun segment dans Chroma.",
                          document_id=doc_id)
            elif row.get("chunk_count") != count:
                add_issue("chunk_count_mismatch",
                          f"chunk_count PostgreSQL={row.get('chunk_count')} mais Chroma contient {count} segment(s).",
                          document_id=doc_id, expected=row.get("chunk_count"), actual=count)
            if count:
                categories = {meta.get("category") for meta in chunks}
                if categories != {row.get("category")}:
                    add_issue("category_mismatch",
                              f"Catégorie PostgreSQL={row.get('category')!r}, catégories Chroma={sorted(categories, key=str)!r}.",
                              document_id=doc_id, expected=row.get("category"),
                              actual=sorted(categories, key=str))
        else:
            if count:
                add_issue("non_indexed_chunks",
                          f"Statut PostgreSQL={status!r} mais {count} segment(s) présents dans Chroma.",
                          document_id=doc_id, status=status, count=count)
            if status == "failed":
                failed_documents.append({"document_id": doc_id, "index_error": row.get("index_error")})
            elif status == "stored":
                stored_documents.append(doc_id)
            elif status == "processing":
                updated_at = _as_datetime(row.get("updated_at"))
                if updated_at and current_time - updated_at > timedelta(minutes=stale_minutes):
                    stale_processing.append(doc_id)
                    add_issue("stale_processing",
                              f"Document en processing depuis plus de {stale_minutes} minute(s).",
                              document_id=doc_id, updated_at=updated_at.isoformat())

    for doc_id, chunks in by_document.items():
        if doc_id is None or str(doc_id) not in docs_by_id:
            add_issue("orphan_chunks", f"{len(chunks)} segment(s) sans document PostgreSQL.",
                      document_id=doc_id, count=len(chunks))

    known_models = {value for value in model_values if value is not None}
    missing_model_count = sum(1 for value in model_values if value is None)
    if missing_model_count:
        add_issue("missing_embedding_model",
                  f"{missing_model_count} segment(s) sans embedding_model dans leurs métadonnées.",
                  count=missing_model_count)
    if len(known_models) > 1:
        add_issue("mixed_embedding_models",
                  f"Plusieurs modèles d'embeddings dans l'index : {sorted(known_models)!r}.",
                  models=sorted(known_models))
    if expected_model and known_models and known_models != {expected_model}:
        add_issue("embedding_model_mismatch",
                  f"Modèle attendu {expected_model!r}, modèles trouvés {sorted(known_models)!r}.",
                  expected=expected_model, actual=sorted(known_models))

    model_counts = Counter("null" if value is None else str(value) for value in model_values)
    status_counts = Counter(str(row.get("status")) for row in documents)
    return {
        "ok": not issues,
        "summary": {
            "documents": len(documents),
            "chunks": len(chunk_ids),
            "statuses": dict(status_counts),
            "issues": len(issues),
        },
        "issues": issues,
        "embedding_models": dict(model_counts),
        "failed_documents": failed_documents,
        "stored_documents": stored_documents,
        "stale_processing": stale_processing,
    }
