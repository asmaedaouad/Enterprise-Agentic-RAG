"""Utilisateurs, rôles et clés API stockés dans PostgreSQL (Phase 5A).

La table `api_users` est créée par `database/init.sql` et `db.init_db()`. Les fonctions
ci-dessous ne renvoient jamais `key_hash` : la clé en clair n'existe qu'au moment de la
création ou de la rotation, puis n'est plus récupérable.
"""
import re
from collections.abc import Iterable

from src.auth.keys import generate_api_key, hash_api_key, key_prefix, verify_api_key
from src.auth.principal import Principal
from src.auth.roles import (categories_for_role, normalize_categories, normalize_role)
from src.document_management import db

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
PUBLIC_COLUMNS = "username, role, allowed_categories, active, created_at, updated_at"


def _clean(row: dict | None) -> dict | None:
    if row is None:
        return None
    row = dict(row)
    row["allowed_categories"] = tuple(sorted(row.get("allowed_categories") or ()))
    return row


def _validate_username(username: str) -> str:
    username = str(username or "").strip().casefold()
    if not USERNAME_RE.match(username):
        raise ValueError("Nom d'utilisateur invalide : 3 à 64 caractères [a-z0-9._-], commençant par une lettre ou un chiffre.")
    return username


def _validate_api_key(raw_key: str) -> str:
    raw_key = str(raw_key or "").strip()
    if not raw_key.startswith("atk_") or len(raw_key) < 24:
        raise ValueError("Clé API invalide : préfixe « atk_ » et au moins 24 caractères attendus.")
    return raw_key


def create_user(username: str, role: str, allowed_categories: Iterable[str] | str | None = None,
                api_key: str | None = None) -> tuple[dict, str]:
    """Crée un utilisateur et renvoie (ligne publique, clé en clair montrée une seule fois)."""
    username = _validate_username(username)
    role = normalize_role(role)
    categories = (normalize_categories(allowed_categories) if allowed_categories is not None
                  else categories_for_role(role))
    if not categories:
        raise ValueError("Un utilisateur doit avoir au moins une catégorie autorisée.")
    raw_key = _validate_api_key(api_key) if api_key else generate_api_key()
    with db.connect() as conn:
        row = conn.execute(
            f"""INSERT INTO api_users (username, role, allowed_categories, key_prefix, key_hash)
                VALUES (%s, %s, %s, %s, %s) RETURNING {PUBLIC_COLUMNS}""",
            (username, role, sorted(categories), key_prefix(raw_key), hash_api_key(raw_key)),
        ).fetchone()
    return _clean(row), raw_key


def list_users() -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute(f"SELECT {PUBLIC_COLUMNS} FROM api_users ORDER BY username").fetchall()
    return [_clean(row) for row in rows]


def get_user(username: str) -> dict | None:
    with db.connect() as conn:
        row = conn.execute(f"SELECT {PUBLIC_COLUMNS} FROM api_users WHERE username = %s",
                           (_validate_username(username),)).fetchone()
    return _clean(row)


def set_active(username: str, active: bool) -> dict | None:
    with db.connect() as conn:
        row = conn.execute(
            f"""UPDATE api_users SET active = %s, updated_at = now()
                WHERE username = %s RETURNING {PUBLIC_COLUMNS}""",
            (bool(active), _validate_username(username)),
        ).fetchone()
    return _clean(row)


def rotate_key(username: str) -> tuple[dict, str]:
    """Remplace la clé : l'ancienne cesse immédiatement de fonctionner."""
    raw_key = generate_api_key()
    with db.connect() as conn:
        row = conn.execute(
            f"""UPDATE api_users SET key_prefix = %s, key_hash = %s, updated_at = now()
                WHERE username = %s RETURNING {PUBLIC_COLUMNS}""",
            (key_prefix(raw_key), hash_api_key(raw_key), _validate_username(username)),
        ).fetchone()
    if row is None:
        raise ValueError(f"Utilisateur introuvable : {username!r}.")
    return _clean(row), raw_key


def delete_user(username: str) -> dict | None:
    with db.connect() as conn:
        row = conn.execute(f"DELETE FROM api_users WHERE username = %s RETURNING {PUBLIC_COLUMNS}",
                           (_validate_username(username),)).fetchone()
    return _clean(row)


def authenticate(raw_key: str) -> Principal | None:
    """Retrouve l'utilisateur actif dont la clé correspond, sinon None.

    On filtre d'abord par préfixe (index), puis on vérifie le haché. Une erreur
    PostgreSQL remonte à l'appelant, qui décide de renvoyer 503.
    """
    if not isinstance(raw_key, str) or not raw_key.strip():
        return None
    raw_key = raw_key.strip()
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT username, role, allowed_categories, active, key_hash FROM api_users "
            "WHERE key_prefix = %s AND active = true",
            (key_prefix(raw_key),),
        ).fetchall()
    for row in rows:
        if verify_api_key(raw_key, row["key_hash"]):
            return Principal(
                username=row["username"],
                role=row["role"],
                allowed_categories=frozenset(row.get("allowed_categories") or ()),
                active=bool(row["active"]),
            )
    return None
