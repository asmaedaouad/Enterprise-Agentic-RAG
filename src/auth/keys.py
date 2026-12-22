"""Génération et vérification des clés API (Phase 5A).

Une clé n'est jamais stockée en clair : PostgreSQL ne garde qu'un préfixe (pour
retrouver la ligne sans parcourir toute la table) et un dérivé PBKDF2-HMAC-SHA256
avec un sel aléatoire. La comparaison finale est à temps constant.
"""
import hashlib
import hmac
import secrets

KEY_PREFIX = "atk_"
PREFIX_LENGTH = 12                 # « atk_ » + 8 caractères : identification rapide, pas un secret
PBKDF2_ITERATIONS = 200_000        # la clé est déjà aléatoire (256 bits) ; ce coût protège un vol de base
HASH_ALGORITHM = "pbkdf2_sha256"


def generate_api_key() -> str:
    """Nouvelle clé aléatoire, montrée une seule fois à la création."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def key_prefix(raw_key: str) -> str:
    """Préfixe indexable : ne révèle que les premiers caractères de la clé."""
    return (raw_key or "")[:PREFIX_LENGTH]


def hash_api_key(raw_key: str) -> str:
    """Dérive la clé avec un sel neuf : deux clés identiques donnent des hachés différents."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", raw_key.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"{HASH_ALGORITHM}${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_api_key(raw_key: str, stored: str) -> bool:
    """Vrai si la clé correspond au haché stocké. Toute valeur malformée est refusée."""
    if not raw_key or not stored:
        return False
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$")
        if algorithm != HASH_ALGORITHM:
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", raw_key.encode("utf-8"),
                                     bytes.fromhex(salt_hex), int(iterations))
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(actual, expected)
