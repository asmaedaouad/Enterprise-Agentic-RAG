"""Teste l'API sans PostgreSQL : la couche db est remplacée par un dictionnaire en mémoire."""
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import main
from src.document_management import db, upload
from src.ingestion import pipeline

PDF = Path(__file__).resolve().parents[1] / "data" / "documents" / "hr" / "02_Employee_Handbook.pdf"


@pytest.fixture
def client(monkeypatch, tmp_path):
    store = {}
    monkeypatch.setattr(upload, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(db, "init_db", lambda: None)
    monkeypatch.setattr(main, "AUTO_INDEX", False)                    # l'indexation a ses propres tests
    monkeypatch.setattr(pipeline, "remove_from_index", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "sync_after_update", lambda *a, **k: None)
    monkeypatch.setattr(db, "find_by_hash", lambda h: next((r for r in store.values() if r["file_hash"] == h), None))

    def insert(m):
        store[m.document_id] = dict(m.__dict__)
        return store[m.document_id]

    def update(i, fields):
        if i not in store:
            return None
        store[i].update({k: v for k, v in fields.items() if k in db.UPDATABLE})
        store[i]["updated_at"] = datetime.now(timezone.utc)
        return store[i]

    monkeypatch.setattr(db, "insert_document", insert)
    monkeypatch.setattr(db, "get_document", store.get)
    monkeypatch.setattr(db, "update_document", update)
    monkeypatch.setattr(db, "list_documents", lambda c=None, s=None: [r for r in store.values() if (not c or r["category"] == c) and (not s or r["status"] == s)])
    monkeypatch.setattr(db, "delete_document", lambda i: store.pop(i, None))
    with TestClient(main.app) as c:
        c.tmp = tmp_path
        yield c


def test_full_workflow_on_real_pdf(client):
    r = client.post("/documents/upload", files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")})
    assert r.status_code == 201
    d = r.json()
    assert d["original_filename"] == "02_Employee_Handbook.pdf"
    assert (d["category"], d["subcategory"], d["department"]) == ("HR", "Employee Policies", "Human Resources")
    assert (d["title"], d["version"], d["document_type"]) == ("Employee Handbook", "4.0", "Handbook")
    assert d["document_date"] == "2026-01-01"
    assert d["status"] == "stored" and d["category_source"] == "content"
    assert d["storage_path"] == f"originals/{d['document_id']}.pdf"
    assert (client.tmp / d["storage_path"]).read_bytes() == PDF.read_bytes()   # original intact
    assert len(d["file_hash"]) == 64


def test_duplicate_and_same_name(client):
    a = client.post("/documents/upload", files={"file": ("notes.txt", b"first", "text/plain")})
    assert a.status_code == 201
    assert client.post("/documents/upload", files={"file": ("copy.txt", b"first", "text/plain")}).status_code == 409
    b = client.post("/documents/upload", files={"file": ("notes.txt", b"second", "text/plain")}).json()
    assert a.json()["document_id"] != b["document_id"]


def test_manual_correction(client):
    d = client.post("/documents/upload", files={"file": ("My_Doc.txt", b"Lorem ipsum", "text/plain")}).json()
    assert d["category"] == "General" and d["category_source"] == "default"
    r = client.patch(f"/documents/{d['document_id']}", json={"category": "Finance", "version": "2.0"})
    assert r.status_code == 200
    fixed = r.json()
    assert (fixed["category"], fixed["department"], fixed["version"], fixed["category_source"]) == ("Finance", "Finance", "2.0", "manual")
    assert client.patch(f"/documents/{d['document_id']}", json={"category": "Nope"}).status_code == 422
    assert client.patch(f"/documents/{d['document_id']}", json={"title": None}).status_code == 422
    assert client.patch(f"/documents/{d['document_id']}", json={}).status_code == 400
    assert client.patch("/documents/00000000-0000-0000-0000-000000000000", json={"version": "1"}).status_code == 404


def test_list_get_delete(client):
    d = client.post("/documents/upload", files={"file": ("HR_Leave.txt", b"leave rules", "text/plain")}).json()
    assert [x["document_id"] for x in client.get("/documents?category=HR&status=stored").json()] == [d["document_id"]]
    assert client.get(f"/documents/{d['document_id']}").status_code == 200
    assert client.delete(f"/documents/{d['document_id']}").status_code == 200
    assert not (client.tmp / d["storage_path"]).exists()
    assert client.get(f"/documents/{d['document_id']}").status_code == 404


def test_rejections(client):
    assert client.post("/documents/upload", files={"file": ("a.exe", b"x", "application/octet-stream")}).status_code == 415
    assert client.post("/documents/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")}).status_code == 422
    assert client.post("/documents/upload", files={"file": ("a.txt", b"", "text/plain")}).status_code == 400
    assert client.get("/documents/not-a-uuid").status_code == 422
