"""Stockage PostgreSQL des conversations et des messages.

Séparation volontaire : les conversations ne sont jamais écrites dans Chroma ni dans la table
`documents`. Une réponse de l'assistant y est conservée pour l'historique et le suivi de
conversation, jamais comme preuve vérifiée pour une réponse ultérieure.
"""
import json
import uuid

from src.document_management import db

CONVERSATION_COLUMNS = "conversation_id, username, title, created_at, updated_at"
MESSAGE_COLUMNS = ("message_id, conversation_id, role, content, request_id, sources, warnings, "
                   "refused, model, seconds, created_at")
DEFAULT_TITLE = "New conversation"


def _conversation(row: dict | None) -> dict | None:
    if row is None:
        return None
    row = dict(row)
    row["conversation_id"] = str(row["conversation_id"])
    return row


def _message(row: dict) -> dict:
    row = dict(row)
    row["message_id"] = str(row["message_id"])
    row["conversation_id"] = str(row["conversation_id"])
    for key in ("sources", "warnings"):
        if isinstance(row.get(key), str):
            try:
                row[key] = json.loads(row[key])
            except Exception:
                row[key] = []
    return row


def list_conversations(username: str) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute(
            f"""SELECT {CONVERSATION_COLUMNS},
                       (SELECT count(*) FROM messages m WHERE m.conversation_id = c.conversation_id) AS message_count
                FROM conversations c WHERE username = %s ORDER BY updated_at DESC, created_at DESC""",
            (username,),
        ).fetchall()
    return [{**_conversation(row), "message_count": int(row.get("message_count") or 0)} for row in rows]


def create_conversation(username: str, title: str | None = None) -> dict:
    conversation_id = str(uuid.uuid4())
    clean_title = " ".join(str(title or "").split())[:120] or DEFAULT_TITLE
    with db.connect() as conn:
        row = conn.execute(
            f"""INSERT INTO conversations (conversation_id, username, title)
                VALUES (%s, %s, %s) RETURNING {CONVERSATION_COLUMNS}""",
            (conversation_id, username, clean_title),
        ).fetchone()
    return {**_conversation(row), "message_count": 0}


def get_conversation(conversation_id: str, username: str) -> dict | None:
    with db.connect() as conn:
        row = conn.execute(
            f"SELECT {CONVERSATION_COLUMNS} FROM conversations WHERE conversation_id = %s AND username = %s",
            (conversation_id, username),
        ).fetchone()
    return _conversation(row)


def rename_conversation(conversation_id: str, username: str, title: str) -> dict | None:
    clean_title = " ".join(str(title or "").split())[:120]
    if not clean_title:
        raise ValueError("Titre vide.")
    with db.connect() as conn:
        row = conn.execute(
            f"""UPDATE conversations SET title = %s, updated_at = now()
                WHERE conversation_id = %s AND username = %s RETURNING {CONVERSATION_COLUMNS}""",
            (clean_title, conversation_id, username),
        ).fetchone()
    return _conversation(row)


def delete_conversation(conversation_id: str, username: str) -> dict | None:
    with db.connect() as conn:
        row = conn.execute(
            f"DELETE FROM conversations WHERE conversation_id = %s AND username = %s RETURNING {CONVERSATION_COLUMNS}",
            (conversation_id, username),
        ).fetchone()
    return _conversation(row)


def list_messages(conversation_id: str) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT {MESSAGE_COLUMNS} FROM messages WHERE conversation_id = %s ORDER BY created_at, message_id",
            (conversation_id,),
        ).fetchall()
    return [_message(row) for row in rows]


def add_message(conversation_id: str, role: str, content: str, *, request_id: str | None = None,
                sources: list | None = None, warnings: list | None = None, refused: bool = False,
                model: str | None = None, seconds: float | None = None) -> dict:
    if role not in ("user", "assistant"):
        raise ValueError("Rôle invalide.")
    message_id = str(uuid.uuid4())
    with db.connect() as conn:
        row = conn.execute(
            f"""INSERT INTO messages
                (message_id, conversation_id, role, content, request_id, sources, warnings, refused, model, seconds)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s) RETURNING {MESSAGE_COLUMNS}""",
            (message_id, conversation_id, role, content, request_id,
             json.dumps(sources or [], ensure_ascii=False), json.dumps(warnings or [], ensure_ascii=False),
             bool(refused), model, seconds),
        ).fetchone()
        conn.execute("UPDATE conversations SET updated_at = now() WHERE conversation_id = %s",
                     (conversation_id,))
    return _message(row)


def set_title_if_default(conversation_id: str, question: str) -> None:
    """Donne un titre lisible à une nouvelle conversation à partir de la première question."""
    title = " ".join(str(question or "").split())[:60].strip()
    if not title:
        return
    with db.connect() as conn:
        conn.execute(
            "UPDATE conversations SET title = %s, updated_at = now() WHERE conversation_id = %s AND title = %s",
            (title, conversation_id, DEFAULT_TITLE),
        )
