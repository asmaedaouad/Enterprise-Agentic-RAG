"""API de gestion documentaire. Lancer :  python -m uvicorn src.main:app --reload"""
import re
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import AUTO_INDEX, MAX_FILE_SIZE
from src.document_management import db
from src.document_management.upload import (correct_document, ensure_storage, process_upload,
                                            remove_document)
from src.document_management.validation import ValidationError
from src.ingestion import pipeline

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
NOT_NULLABLE = {"title", "category", "department", "document_type", "version"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_storage()
    db.init_db()
    yield


app = FastAPI(title="AtlasTech - Document Management", lifespan=lifespan)


class DocumentUpdate(BaseModel):
    """Correction manuelle : n'envoie que les champs à changer."""
    title: str | None = Field(default=None, min_length=1, max_length=300)
    category: Literal["HR", "IT", "Finance", "Projects", "General"] | None = None
    subcategory: str | None = Field(default=None, max_length=100)
    department: str | None = Field(default=None, min_length=1, max_length=100)
    document_type: str | None = Field(default=None, min_length=1, max_length=100)
    version: str | None = Field(default=None, min_length=1, max_length=20)
    document_date: date | None = None


def _check_id(document_id: str) -> None:
    if not UUID_RE.match(document_id):
        raise HTTPException(422, "document_id invalide (UUID attendu).")


@app.post("/documents/upload", status_code=201)
async def upload_document(background: BackgroundTasks, file: UploadFile = File(...)):
    data = await file.read(MAX_FILE_SIZE + 1)   # on ne lit jamais plus que la limite + 1 octet
    try:
        row = process_upload(file.filename, data)
    except ValidationError as exc:
        raise HTTPException(exc.status_code, exc.message)
    if AUTO_INDEX:      # l'indexation (embeddings) peut durer : la réponse part tout de suite, status = stored
        background.add_task(pipeline.index_document, row["document_id"])   # puis processing -> indexed | failed
    return row


@app.post("/documents/{document_id}/index", status_code=202)
def index_document(document_id: str, background: BackgroundTasks):
    """(Ré)indexe un document : après un échec (status failed), ou pour tout recalculer."""
    _check_id(document_id)
    if not db.get_document(document_id):
        raise HTTPException(404, "Document introuvable.")
    background.add_task(pipeline.index_document, document_id)
    return {"document_id": document_id, "message": "Indexation lancée : suivre le champ status avec GET /documents/{id}."}


@app.get("/documents")
def list_documents(category: str | None = None, status: str | None = None):
    return db.list_documents(category, status)


@app.get("/documents/{document_id}")
def get_document(document_id: str):
    _check_id(document_id)
    row = db.get_document(document_id)
    if not row:
        raise HTTPException(404, "Document introuvable.")
    return row


@app.patch("/documents/{document_id}")
def update_document(document_id: str, body: DocumentUpdate, background: BackgroundTasks):
    _check_id(document_id)
    fields = body.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(400, "Aucun champ à modifier.")
    if any(fields.get(k, "x") is None for k in NOT_NULLABLE):
        raise HTTPException(422, f"Ces champs ne peuvent pas être null : {sorted(NOT_NULLABLE)}.")
    row = correct_document(document_id, fields)
    if not row:
        raise HTTPException(404, "Document introuvable.")
    background.add_task(pipeline.sync_after_update, document_id, fields)   # index cohérent avec PostgreSQL
    return row


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    _check_id(document_id)
    try:
        pipeline.remove_from_index(document_id)      # d'abord l'index : s'il échoue, rien n'est supprimé, on peut réessayer
    except Exception as exc:
        raise HTTPException(500, f"Suppression dans l'index impossible, document conservé : {exc}")
    row = remove_document(document_id)
    if not row:
        raise HTTPException(404, "Document introuvable.")
    return {"deleted": document_id}
