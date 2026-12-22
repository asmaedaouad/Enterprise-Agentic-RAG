"""Tests du contrôle de cohérence PostgreSQL <-> Chroma (sans PostgreSQL réel)."""
from datetime import datetime, timedelta, timezone

import pytest
from test_ingestion_indexing import FakeEmbedder

from src.ingestion.chunking import Chunk
from src.ingestion.indexing import VectorStore
from src.ingestion.reconciliation import build_report

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
MODEL = "FakeEmbedder:faux-v1"


@pytest.fixture
def store(tmp_path):
    return VectorStore(path=tmp_path / "chroma", collection="test")


def _add_doc(store, document_id, category="HR", n=2):
    chunks = [
        Chunk(chunk_id=f"{document_id}_{index:04d}", document_id=document_id, title=f"Doc {document_id}",
              section="Section", page_start=1, page_end=1, chunk_index=index,
              text=f"texte {document_id} {index}", n_tokens=3)
        for index in range(n)
    ]
    store.add_chunks(chunks, FakeEmbedder(), category=category)
    return chunks


def _row(document_id="d1", category="HR", status="indexed", chunk_count=2,
         updated_at=None, index_error=None):
    return {
        "document_id": document_id,
        "category": category,
        "status": status,
        "chunk_count": chunk_count,
        "updated_at": updated_at or NOW,
        "index_error": index_error,
    }


def test_rapport_ok_quand_tout_est_coherent(store):
    _add_doc(store, "d1", n=2)
    report = build_report([_row("d1", chunk_count=2)], store, expected_model=MODEL, now=NOW)
    assert report["ok"] is True
    assert report["issues"] == []
    assert report["summary"]["documents"] == 1
    assert report["summary"]["chunks"] == 2
    assert report["embedding_models"] == {MODEL: 2}


def test_detecte_chunk_count_different_et_segments_manquants(store):
    _add_doc(store, "d1", n=2)
    mismatch = build_report([_row("d1", chunk_count=5)], store, expected_model=MODEL, now=NOW)
    assert mismatch["ok"] is False
    assert {issue["type"] for issue in mismatch["issues"]} == {"chunk_count_mismatch"}

    missing = build_report([_row("d1", chunk_count=2), _row("d2", chunk_count=3)], store,
                           expected_model=MODEL, now=NOW)
    assert missing["ok"] is False
    assert {issue["type"] for issue in missing["issues"]} == {"missing_chunks"}


def test_detecte_categorie_incoherente(store):
    _add_doc(store, "d1", category="HR", n=2)
    report = build_report([_row("d1", category="Finance", chunk_count=2)], store, expected_model=MODEL, now=NOW)
    assert report["ok"] is False
    assert {issue["type"] for issue in report["issues"]} == {"category_mismatch"}


def test_detecte_segments_orphelins(store):
    _add_doc(store, "d1", n=1)
    _add_doc(store, "ghost", n=2)
    report = build_report([_row("d1", chunk_count=1)], store, expected_model=MODEL, now=NOW)
    orphan = [issue for issue in report["issues"] if issue["type"] == "orphan_chunks"]
    assert report["ok"] is False and len(orphan) == 1 and orphan[0]["document_id"] == "ghost"


def test_detecte_modeles_melanges_ou_inattendus(store):
    _add_doc(store, "d1", n=2)
    got = store.collection.get(where={"document_id": "d1"}, include=["metadatas"])
    store.collection.update(ids=[got["ids"][0]],
                            metadatas=[{**got["metadatas"][0], "embedding_model": "Other:model"}])
    report = build_report([_row("d1", chunk_count=2)], store, expected_model=MODEL, now=NOW)
    types = {issue["type"] for issue in report["issues"]}
    assert report["ok"] is False
    assert {"mixed_embedding_models", "embedding_model_mismatch"} <= types


def test_detecte_processing_bloque_mais_pas_un_processing_recent(store):
    stale = _row("stale", status="processing", chunk_count=None, updated_at=NOW - timedelta(hours=2))
    fresh = _row("fresh", status="processing", chunk_count=None, updated_at=NOW - timedelta(minutes=5))
    report = build_report([stale, fresh], store, expected_model=MODEL, now=NOW, stale_minutes=30)
    assert report["ok"] is False
    assert report["stale_processing"] == ["stale"]
    assert [issue["type"] for issue in report["issues"]] == ["stale_processing"]


def test_segments_sur_document_non_indexe_et_rapport_failed_stored(store):
    _add_doc(store, "d1", n=2)
    rows = [
        _row("d1", status="failed", chunk_count=2, index_error="erreur"),
        _row("d2", status="stored", chunk_count=None),
        _row("d3", status="failed", chunk_count=None, index_error="Ollama arrêté"),
    ]
    report = build_report(rows, store, expected_model=MODEL, now=NOW)
    assert report["ok"] is False
    assert [issue["type"] for issue in report["issues"]] == ["non_indexed_chunks"]
    assert {item["document_id"] for item in report["failed_documents"]} == {"d1", "d3"}
    assert report["stored_documents"] == ["d2"]
