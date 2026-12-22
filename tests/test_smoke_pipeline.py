"""Smoke test déterministe : upload -> validation -> stockage -> indexation -> retrieval -> génération -> citations.

Aucun service externe : stockage et Chroma temporaires, base en mémoire, faux embedder et faux LLM.
"""
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_generation import FakeLLM
from test_ingestion_indexing import FakeEmbedder

from src import main
from src.document_management import db, upload
from src.generation.generator import answer_question
from src.ingestion import indexing, pipeline
from src.ingestion.indexing import VectorStore
from src.retrieval.retriever import retrieve

PDF = Path(__file__).resolve().parents[1] / "data" / "documents" / "hr" / "02_Employee_Handbook.pdf"
QUESTION = "how many working days of paid annual leave"


@pytest.fixture
def env(monkeypatch, tmp_path):
    rows = {}
    store = VectorStore(path=tmp_path / "chroma", collection="smoke")

    def set_status(document_id, status, chunk_count=None, error=None):
        if document_id not in rows:
            return None
        rows[document_id].update(status=status, chunk_count=chunk_count, index_error=error)
        return rows[document_id]

    def insert(meta):
        rows[meta.document_id] = {**meta.__dict__, "chunk_count": None, "index_error": None}
        return rows[meta.document_id]

    def update(document_id, fields):
        if document_id not in rows:
            return None
        rows[document_id].update({k: v for k, v in fields.items() if k in db.UPDATABLE})
        rows[document_id]["updated_at"] = datetime.now(timezone.utc)
        return rows[document_id]

    monkeypatch.setattr(upload, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "get_store", lambda: store)
    monkeypatch.setattr(indexing, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(main, "AUTO_INDEX", True)
    monkeypatch.setattr(db, "init_db", lambda: None)
    monkeypatch.setattr(db, "find_by_hash", lambda h: next((r for r in rows.values() if r["file_hash"] == h), None))
    monkeypatch.setattr(db, "insert_document", insert)
    monkeypatch.setattr(db, "get_document", rows.get)
    monkeypatch.setattr(db, "update_document", update)
    monkeypatch.setattr(db, "delete_document", lambda i: rows.pop(i, None))
    monkeypatch.setattr(db, "set_index_status", set_status)
    return type("Env", (), {"rows": rows, "store": store, "tmp": tmp_path})


def test_smoke_upload_index_retrieve_generate(env):
    with TestClient(main.app) as client:
        response = client.post("/documents/upload", files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")})
        assert response.status_code == 201
        document_id = response.json()["document_id"]
        assert response.json()["status"] == "stored"

        document = client.get(f"/documents/{document_id}").json()
        assert document["status"] == "indexed" and document["index_error"] is None
        assert document["chunk_count"] == env.store.count(document_id) > 0

    hits = retrieve(QUESTION, k=3, mode="hybrid", store=env.store, embedder=FakeEmbedder())
    assert hits and all(hit["citation"] for hit in hits)

    llm = FakeLLM("Employees receive 24 working days of annual leave [1].")
    result = answer_question(QUESTION, k=3, mode="hybrid", llm=llm, store=env.store, embedder=FakeEmbedder())
    assert not result["refused"]
    assert result["sources"] and result["sources"][0]["citation"]
    assert "no_citation" not in result["warnings"]
    assert "invalid_citation" not in result["warnings"]
