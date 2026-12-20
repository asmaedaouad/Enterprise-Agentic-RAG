"""Étape 7 : upload -> indexation (statuts, suppression, cohérence après PATCH).
Sans PostgreSQL ni Ollama : la base est un dictionnaire et l'embedder un faux (sac de mots)."""
import shutil
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from helpers import DOCS
from test_ingestion_indexing import FakeEmbedder

from src import main
from src.document_management import db, upload
from src.ingestion import indexing, pipeline
from src.ingestion.indexing import VectorStore

PDF = DOCS / "hr" / "02_Employee_Handbook.pdf"


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Base en mémoire + index Chroma temporaire + faux embedder. `history` garde les statuts successifs."""
    rows, history = {}, []
    store = VectorStore(path=tmp_path / "chroma", collection="test")
    (tmp_path / "originals").mkdir()

    def set_status(i, status, chunk_count=None, error=None):
        if i not in rows:
            return None
        rows[i].update(status=status, chunk_count=chunk_count, index_error=error)
        history.append(status)
        return rows[i]

    def insert(m):
        rows[m.document_id] = {**m.__dict__, "chunk_count": None, "index_error": None}
        return rows[m.document_id]

    def update(i, fields):
        if i not in rows:
            return None
        rows[i].update({k: v for k, v in fields.items() if k in db.UPDATABLE})
        rows[i]["updated_at"] = datetime.now(timezone.utc)
        return rows[i]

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
    return type("Env", (), {"rows": rows, "history": history, "store": store, "tmp": tmp_path})


@pytest.fixture
def client(env):
    with TestClient(main.app) as c:
        yield c


def _upload(client, name=PDF.name, data=None):
    return client.post("/documents/upload", files={"file": (name, data or PDF.read_bytes(), "application/pdf")})


# ---------------------------------------------------------------- upload -> indexation

def test_upload_indexe_le_document(client, env):
    r = _upload(client)
    assert r.status_code == 201 and r.json()["status"] == "stored"      # la réponse part avant l'indexation
    doc = client.get(f"/documents/{r.json()['document_id']}").json()
    assert doc["status"] == "indexed" and doc["index_error"] is None
    assert env.history == ["processing", "indexed"]
    assert doc["chunk_count"] == env.store.count(doc["document_id"]) > 10
    meta = env.store.collection.get(limit=1, include=["metadatas"])["metadatas"][0]
    assert meta["category"] == "HR" and meta["document_id"] == doc["document_id"]   # UUID, pas le nom du fichier


def test_format_non_indexable_est_marque_failed(client, env):
    r = client.post("/documents/upload", files={"file": ("notes.txt", b"hello world", "text/plain")})
    doc = client.get(f"/documents/{r.json()['document_id']}").json()
    assert doc["status"] == "failed" and "non indexable" in doc["index_error"]
    assert env.store.count() == 0


def test_erreur_embeddings_failed_sans_segments_orphelins(client, env, monkeypatch):
    class Broken(FakeEmbedder):
        def embed_passages(self, texts):
            raise ConnectionError("Ollama est arrêté")
    monkeypatch.setattr(indexing, "get_embedder", lambda: Broken())
    r = _upload(client)
    assert r.status_code == 201                                          # l'upload, lui, a réussi
    doc = client.get(f"/documents/{r.json()['document_id']}").json()
    assert doc["status"] == "failed" and "Ollama est arrêté" in doc["index_error"]
    assert env.store.count() == 0 and env.history == ["processing", "failed"]


def test_reindexation_manuelle_apres_echec_sans_doublons(client, env, monkeypatch):
    monkeypatch.setattr(main, "AUTO_INDEX", False)
    doc_id = _upload(client).json()["document_id"]
    assert client.get(f"/documents/{doc_id}").json()["status"] == "stored"
    assert client.post(f"/documents/{doc_id}/index").status_code == 202
    n = env.store.count()
    assert n > 0 and client.get(f"/documents/{doc_id}").json()["status"] == "indexed"
    client.post(f"/documents/{doc_id}/index")
    assert env.store.count() == n                                        # pas de doublons
    assert client.post("/documents/00000000-0000-0000-0000-000000000000/index").status_code == 404
    assert client.post("/documents/nope/index").status_code == 422


def test_pdf_sans_texte_failed(env):
    shutil.copy(PDF, env.tmp / "originals" / "x.pdf")
    env.rows["x"] = {"document_id": "x", "file_type": "PDF", "storage_path": "originals/x.pdf", "title": "T",
                     "category": "HR", "status": "stored"}
    import src.ingestion.pipeline as p
    orig = p.build_chunks
    p.build_chunks = lambda *a, **k: []
    try:
        assert pipeline.index_document("x")["status"] == "failed"
    finally:
        p.build_chunks = orig
    assert "Aucun texte" in env.rows["x"]["index_error"]


def test_document_supprime_pendant_l_indexation(env, client, monkeypatch):
    monkeypatch.setattr(main, "AUTO_INDEX", False)
    doc_id = _upload(client).json()["document_id"]

    class DeletedMidway(FakeEmbedder):
        def embed_passages(self, texts):
            env.rows.pop(doc_id, None)         # l'utilisateur supprime le document pendant le calcul des vecteurs
            return super().embed_passages(texts)
    assert pipeline.index_document(doc_id, embedder=DeletedMidway()) is None
    assert env.store.count(doc_id) == 0        # les segments écrits entre-temps sont retirés : pas d'orphelins


# ---------------------------------------------------------------- suppression

def test_suppression_retire_aussi_les_segments(client, env):
    doc_id = _upload(client).json()["document_id"]
    assert env.store.count(doc_id) > 0
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert env.store.count() == 0 and client.get(f"/documents/{doc_id}").status_code == 404


def test_suppression_index_en_panne_garde_le_document(client, env, monkeypatch):
    doc_id = _upload(client).json()["document_id"]

    def boom(*a, **k):
        raise RuntimeError("chroma indisponible")
    monkeypatch.setattr(pipeline, "remove_from_index", boom)
    r = client.delete(f"/documents/{doc_id}")
    assert r.status_code == 500 and "conservé" in r.json()["detail"]
    assert client.get(f"/documents/{doc_id}").status_code == 200        # on peut réessayer
    assert (env.tmp / env.rows[doc_id]["storage_path"]).exists()


# ---------------------------------------------------------------- PATCH : index cohérent

def test_patch_categorie_met_a_jour_l_index_sans_recalculer_les_vecteurs(client, env, monkeypatch):
    doc_id = _upload(client).json()["document_id"]
    calls = []
    monkeypatch.setattr(indexing, "embed_chunks", lambda *a, **k: calls.append(1))
    assert client.patch(f"/documents/{doc_id}", json={"category": "Finance"}).status_code == 200
    metas = env.store.collection.get(where={"document_id": doc_id}, include=["metadatas"])["metadatas"]
    assert {m["category"] for m in metas} == {"Finance"} and not calls
    assert env.store.search("annual leave", FakeEmbedder(), k=3, category="HR") == []
    assert env.store.search("annual leave", FakeEmbedder(), k=3, category="Finance")


def test_patch_titre_reindexe_avec_la_nouvelle_citation(client, env):
    doc_id = _upload(client).json()["document_id"]
    client.patch(f"/documents/{doc_id}", json={"title": "Manuel des employés"})
    hits = env.store.search("annual leave", FakeEmbedder(), k=3)
    assert all(h["citation"].startswith("Manuel des employés") for h in hits)
    assert env.store.count(doc_id) == env.rows[doc_id]["chunk_count"]    # pas de doublons après réindexation


def test_patch_sans_effet_si_non_indexe(client, env, monkeypatch):
    monkeypatch.setattr(main, "AUTO_INDEX", False)
    doc_id = _upload(client).json()["document_id"]
    client.patch(f"/documents/{doc_id}", json={"title": "Autre titre"})
    assert env.store.count() == 0 and env.rows[doc_id]["status"] == "stored"
