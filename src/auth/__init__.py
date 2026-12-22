"""Phase 5A : authentification par clé API et contrôle d'accès par catégorie."""
from src.auth.keys import generate_api_key, hash_api_key, verify_api_key
from src.auth.principal import Principal
from src.auth.roles import CATEGORIES, ROLE_CATEGORIES, ROLES, categories_for_role, normalize_categories
from src.auth.users import (authenticate, create_user, delete_user, get_user, list_users, rotate_key,
                            set_active)

__all__ = [
    "CATEGORIES", "ROLE_CATEGORIES", "ROLES", "Principal",
    "authenticate", "categories_for_role", "create_user", "delete_user", "generate_api_key",
    "get_user", "hash_api_key", "list_users", "normalize_categories", "rotate_key", "set_active",
    "verify_api_key",
]
