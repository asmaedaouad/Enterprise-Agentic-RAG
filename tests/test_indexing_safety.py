"""Phase 1 : sûreté de la réindexation, cohérence des statuts et compensation des suppressions.

Sans PostgreSQL ni Ollama : base en mémoire, Chroma temporaire, faux embedder.
"""
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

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
    rows, history = {}, []
    store = VectorStore(path=tmp_path / "chroma", collection="test")
    (tmp_path / "originals").mkdir()

    def set_status(document_id, status, chunk_count=None, error=None):
        if document_id not in rows:
            return None
        rows[document_id].update(status=status, chunk_count=chunk_count, index_error=error)
        history.append(status)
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
    return type("Env", (), {"rows": rows, "history": history, "store": store, "tmp": tmp_path})


@pytest.fixture
def client(env):
    with TestClient(main.app) as c:
        yield c


def _upload_pdf(client):
    response = client.post("/documents/upload", files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")})
    assert response.status_code == 201
    document_id = response.json()["document_id"]
    document = client.get(f"/documents/{document_id}").json()
    assert document["status"] == "indexed"
    return document_id


def test_reindexation_echouee_preserve_ancien_index(client, env):
    document_id = _upload_pdf(client)
    old_ids = set(env.store.document_chunk_ids(document_id))

    def fail_embed(self, texts):
        raise ConnectionError("Ollama est arrêté")

    BrokenSameModel = type("FakeEmbedder", (FakeEmbedder,), {"embed_passages": fail_embed})
    result = pipeline.index_document(document_id, embedder=BrokenSameModel())

    assert result["status"] == "failed" and "Ollama est arrêté" in result["index_error"]
    assert set(env.store.document_chunk_ids(document_id)) == old_ids
    assert env.store.count(document_id) == len(old_ids) > 0


def test_echec_ecriture_chroma_nettoie_seulement_les_nouveaux_segments(client, env, monkeypatch):
    document_id = _upload_pdf(client)
    old_ids = set(env.store.document_chunk_ids(document_id))
    original_add = env.store.add_chunks

    def partial_write(chunks, **kwargs):
        original_add(chunks[:1], **kwargs)
        raise RuntimeError("écriture Chroma interrompue")

    monkeypatch.setattr(env.store, "add_chunks", partial_write)
    result = pipeline.index_document(document_id, embedder=FakeEmbedder())

    assert result["status"] == "failed" and "écriture Chroma interrompue" in result["index_error"]
    assert set(env.store.document_chunk_ids(document_id)) == old_ids


def test_echec_mise_a_jour_db_preserve_ancien_index(client, env, monkeypatch):
    document_id = _upload_pdf(client)
    old_ids = set(env.store.document_chunk_ids(document_id))
    original_status = db.set_index_status

    def failing_status(document_id, status, chunk_count=None, error=None):
        if status == "indexed":
            raise RuntimeError("DB statut indisponible")
        return original_status(document_id, status, chunk_count=chunk_count, error=error)

    monkeypatch.setattr(db, "set_index_status", failing_status)
    result = pipeline.index_document(document_id, embedder=FakeEmbedder())

    assert result["status"] == "failed" and "DB statut indisponible" in result["index_error"]
    assert set(env.store.document_chunk_ids(document_id)) == old_ids


def test_echec_suppression_anciens_segments_visible_et_reessayable(client, env, monkeypatch):
    document_id = _upload_pdf(client)
    old_ids = set(env.store.document_chunk_ids(document_id))
    original_delete = env.store.delete_chunks
    fail_old = {"value": True}

    def failing_delete(chunk_ids):
        if fail_old["value"] and set(chunk_ids) == old_ids:
            raise RuntimeError("suppression des anciens segments impossible")
        return original_delete(chunk_ids)

    monkeypatch.setattr(env.store, "delete_chunks", failing_delete)
    first = pipeline.index_document(document_id, embedder=FakeEmbedder())

    assert first["status"] == "failed"
    assert "Nettoyage des anciens segments" in first["index_error"]
    all_ids = set(env.store.document_chunk_ids(document_id))
    assert old_ids < all_ids and env.store.count(document_id) > len(old_ids)

    fail_old["value"] = False
    second = pipeline.index_document(document_id, embedder=FakeEmbedder())

    assert second["status"] == "indexed"
    final_ids = env.store.document_chunk_ids(document_id)
    assert len(final_ids) == len(set(final_ids)) == second["chunk_count"] == env.store.count(document_id)


def test_patch_categorie_echec_chroma_marque_failed_et_reindex_repare(client, env, monkeypatch):
    document_id = _upload_pdf(client)
    original_update = env.store.update_category

    def broken_update(*args, **kwargs):
        raise RuntimeError("Chroma catégorie indisponible")

    monkeypatch.setattr(env.store, "update_category", broken_update)
    assert client.patch(f"/documents/{document_id}", json={"category": "Finance"}).status_code == 200

    document = client.get(f"/documents/{document_id}").json()
    assert document["status"] == "failed" and "catégorie" in document["index_error"]
    metas = env.store.collection.get(where={"document_id": document_id}, include=["metadatas"])["metadatas"]
    assert metas and {meta["category"] for meta in metas} == {"HR"}

    monkeypatch.setattr(env.store, "update_category", original_update)
    repaired = pipeline.index_document(document_id, embedder=FakeEmbedder())
    assert repaired["status"] == "indexed"
    metas = env.store.collection.get(where={"document_id": document_id}, include=["metadatas"])["metadatas"]
    assert {meta["category"] for meta in metas} == {"Finance"}


def test_suppression_db_en_echec_rend_l_etat_visible_et_reessayable(client, env, monkeypatch):
    document_id = _upload_pdf(client)

    def failing_delete(_document_id):
        raise RuntimeError("DB suppression indisponible")

    monkeypatch.setattr(db, "delete_document", failing_delete)
    response = client.delete(f"/documents/{document_id}")
    assert response.status_code == 500 and "suppression en base impossible" in response.json()["detail"]

    document = client.get(f"/documents/{document_id}").json()
    assert document["status"] == "failed" and "Suppression impossible" in document["index_error"]
    assert env.store.count(document_id) == 0
    assert (env.tmp / document["storage_path"]).exists()

    monkeypatch.setattr(db, "delete_document", lambda i: env.rows.pop(i, None))
    assert client.delete(f"/documents/{document_id}").status_code == 200
    assert client.get(f"/documents/{document_id}").status_code == 404
    assert not (env.tmp / document["storage_path"]).exists()


def test_echec_suppression_fichier_original_ne_fait_pas_echouer_la_suppression(client, env):
    document_id = _upload_pdf(client)
    document = client.get(f"/documents/{document_id}").json()
    path = env.tmp / document["storage_path"]
    path.unlink()
    path.mkdir()          # unlink() sur un dossier lève une OSError

    assert client.delete(f"/documents/{document_id}").status_code == 200
    assert client.get(f"/documents/{document_id}").status_code == 404
    assert env.store.count(document_id) == 0


def test_indexations_concurrentes_meme_document_sans_doublons(client, env, monkeypatch):
    monkeypatch.setattr(main, "AUTO_INDEX", False)
    response = client.post("/documents/upload", files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")})
    document_id = response.json()["document_id"]

    class SlowEmbedder(FakeEmbedder):
        def embed_passages(self, texts):
            time.sleep(0.15)
            return super().embed_passages(texts)

    results, errors = [], []

    def worker():
        try:
            results.append(pipeline.index_document(document_id, embedder=SlowEmbedder()))
        except Exception as exc:  # pragma: no cover - ne doit pas arriver
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert [r["status"] for r in results] == ["indexed", "indexed"]
    document = env.rows[document_id]
    ids = env.store.document_chunk_ids(document_id)
    assert len(ids) == len(set(ids)) == document["chunk_count"] == env.store.count(document_id)
