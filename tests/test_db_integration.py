"""Tests d'intégration PostgreSQL réels (SQL de db.py et database/init.sql).

Une base temporaire est créée sur le serveur configuré, puis supprimée à la fin.
La base de production « atlastech » n'est jamais modifiée. Si PostgreSQL n'est pas
disponible, ces tests sont ignorés pour conserver des tests unitaires sans Docker.
"""
import uuid
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql

from src.auth.roles import CATEGORIES
from src.conversations import store as conversations_store
from src.document_management import db
from src.document_management.metadata import DocumentMetadata


def _with_database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path="/" + name))


def _meta(**overrides) -> DocumentMetadata:
    document_id = overrides.pop("document_id", str(uuid.uuid4()))
    defaults = {
        "document_id": document_id,
        "original_filename": "sample.pdf",
        "storage_path": f"originals/{document_id}.pdf",
        "file_type": "PDF",
        "file_size": 1234,
        "file_hash": uuid.uuid4().hex * 2,
        "title": "Sample Document",
        "version": "1.0",
        "document_date": date(2026, 1, 1),
        "document_type": "Policy",
        "category": "HR",
        "subcategory": "Leave",
        "department": "Human Resources",
        "category_source": "content",
        "status": "stored",
        "uploaded_at": datetime.now(timezone.utc),
    }
    defaults.update(overrides)
    return DocumentMetadata(**defaults)


@pytest.fixture(scope="module")
def test_database_url():
    admin_url = _with_database(db.DATABASE_URL, "postgres")
    try:
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:
        pytest.skip(f"PostgreSQL indisponible pour les tests d'intégration : {exc}")

    name = f"atlastech_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield _with_database(db.DATABASE_URL, name)
    finally:
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture(autouse=True)
def isolated_database(test_database_url, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_URL", test_database_url)
    db.init_db()
    with db.connect() as conn:
        conn.execute("TRUNCATE TABLE documents")


def test_init_db_est_idempotent_et_cree_les_colonnes():
    db.init_db()
    with db.connect() as conn:
        columns = {row["column_name"] for row in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'documents'"
        )}
    assert {"document_id", "original_filename", "category", "version", "document_date", "file_hash",
            "status", "chunk_count", "index_error"} <= columns


def test_insert_get_find_by_hash():
    meta = _meta()
    row = db.insert_document(meta)
    assert row["document_id"] == meta.document_id
    assert row["file_hash"] == meta.file_hash
    assert row["status"] == "stored" and row["chunk_count"] is None and row["index_error"] is None

    assert db.get_document(meta.document_id) == row
    assert db.find_by_hash(meta.file_hash) == row
    assert db.get_document(str(uuid.uuid4())) is None
    assert db.find_by_hash("0" * 64) is None


def test_hash_en_double_refuse_par_la_contrainte_unique():
    first = _meta()
    db.insert_document(first)
    duplicate = _meta(file_hash=first.file_hash)
    with pytest.raises(psycopg.errors.UniqueViolation):
        db.insert_document(duplicate)


def test_list_documents_filtre_et_trie_par_date_desc():
    now = datetime.now(timezone.utc)
    old = _meta(category="HR", status="stored", uploaded_at=now - timedelta(hours=2))
    middle = _meta(category="IT", status="processing", uploaded_at=now - timedelta(hours=1))
    recent = _meta(category="HR", status="indexed", uploaded_at=now)
    for meta in (old, middle, recent):
        db.insert_document(meta)

    assert [r["document_id"] for r in db.list_documents()] == [
        recent.document_id, middle.document_id, old.document_id]
    assert [r["document_id"] for r in db.list_documents(category="HR")] == [
        recent.document_id, old.document_id]
    assert [r["document_id"] for r in db.list_documents(status="processing")] == [middle.document_id]
    assert [r["document_id"] for r in db.list_documents(category="HR", status="indexed")] == [
        recent.document_id]
    assert db.list_documents(category="Finance") == []


def test_update_document_respecte_les_colonnes_modifiables():
    meta = _meta()
    initial = db.insert_document(meta)
    updated = db.update_document(meta.document_id, {
        "title": "Titre corrige", "version": "2.0", "category": "Finance",
        "department": "Finance", "category_source": "manual",
        "status": "indexed", "file_hash": "f" * 64,
    })
    assert updated["title"] == "Titre corrige" and updated["version"] == "2.0"
    assert updated["category"] == "Finance" and updated["category_source"] == "manual"
    assert updated["status"] == "stored" and updated["file_hash"] == initial["file_hash"]
    assert updated["updated_at"] >= initial["updated_at"]
    assert db.update_document(str(uuid.uuid4()), {"title": "Inconnu"}) is None


def test_set_index_status_transitions():
    meta = _meta()
    db.insert_document(meta)

    processing = db.set_index_status(meta.document_id, "processing")
    assert processing["status"] == "processing" and processing["chunk_count"] is None
    indexed = db.set_index_status(meta.document_id, "indexed", chunk_count=17)
    assert indexed["status"] == "indexed" and indexed["chunk_count"] == 17 and indexed["index_error"] is None
    failed = db.set_index_status(meta.document_id, "failed", error="Ollama indisponible")
    assert failed["status"] == "failed" and failed["index_error"] == "Ollama indisponible"
    assert db.set_index_status(str(uuid.uuid4()), "indexed") is None


def test_delete_document():
    meta = _meta()
    inserted = db.insert_document(meta)
    assert db.delete_document(meta.document_id) == inserted
    assert db.get_document(meta.document_id) is None
    assert db.delete_document(meta.document_id) is None


def _insert_user(username: str) -> None:
    with db.connect() as conn:
        conn.execute(
            """INSERT INTO api_users (username, role, allowed_categories, key_prefix, key_hash)
               VALUES (%s, 'admin', %s, %s, 'pbkdf2_sha256$1$sel$hash')""",
            (username, list(CATEGORIES), username[:12].ljust(8, "x")),
        )


def test_conversations_et_messages_en_base():
    suffix = uuid.uuid4().hex[:8]
    alice, bob = f"alice_{suffix}", f"bob_{suffix}"
    _insert_user(alice)
    _insert_user(bob)

    first = conversations_store.create_conversation(alice)
    assert first["title"] == "New conversation" and first["username"] == alice
    second = conversations_store.create_conversation(alice, "  Congés   2026 ")
    assert second["title"] == "Congés 2026"

    listed = conversations_store.list_conversations(alice)
    assert {row["conversation_id"] for row in listed} == {first["conversation_id"], second["conversation_id"]}
    assert all(row["message_count"] == 0 for row in listed)
    assert conversations_store.list_conversations(bob) == []

    assert conversations_store.get_conversation(first["conversation_id"], bob) is None
    assert conversations_store.get_conversation(first["conversation_id"], alice)["title"] == "New conversation"

    conversations_store.set_title_if_default(first["conversation_id"], "Combien de jours de congés ?")
    assert conversations_store.get_conversation(first["conversation_id"], alice)["title"] == "Combien de jours de congés ?"
    conversations_store.set_title_if_default(second["conversation_id"], "Ne doit pas changer le titre")
    assert conversations_store.get_conversation(second["conversation_id"], alice)["title"] == "Congés 2026"

    user_message = conversations_store.add_message(first["conversation_id"], "user", "Question ?")
    assistant_message = conversations_store.add_message(
        first["conversation_id"], "assistant", "Réponse [1].", request_id="req-1",
        sources=[{"n": 1, "citation": "Employee Handbook, p. 3"}], warnings=["no_citation"],
        refused=False, model="mistral:7b", seconds=12.5)
    messages = conversations_store.list_messages(first["conversation_id"])
    assert [message["message_id"] for message in messages] == [
        user_message["message_id"], assistant_message["message_id"]]
    assert messages[1]["sources"][0]["citation"] == "Employee Handbook, p. 3"
    assert messages[1]["warnings"] == ["no_citation"] and messages[1]["seconds"] == 12.5
    listed = {row["conversation_id"]: row for row in conversations_store.list_conversations(alice)}
    assert listed[first["conversation_id"]]["message_count"] == 2
    assert listed[first["conversation_id"]]["updated_at"] >= listed[first["conversation_id"]]["created_at"]

    renamed = conversations_store.rename_conversation(second["conversation_id"], alice, "  Nouveau titre ")
    assert renamed["title"] == "Nouveau titre"
    with pytest.raises(ValueError):
        conversations_store.rename_conversation(second["conversation_id"], alice, "   ")
    assert conversations_store.rename_conversation(second["conversation_id"], bob, "Vol") is None
    with pytest.raises(ValueError):
        conversations_store.add_message(second["conversation_id"], "system", "x")

    assert conversations_store.delete_conversation(first["conversation_id"], bob) is None
    deleted = conversations_store.delete_conversation(first["conversation_id"], alice)
    assert deleted["conversation_id"] == first["conversation_id"]
    assert conversations_store.list_messages(first["conversation_id"]) == []
    assert conversations_store.get_conversation(first["conversation_id"], alice) is None
