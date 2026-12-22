"""Rôles et catégories autorisées (Phase 5A).

Un rôle est un raccourci lisible vers un ensemble de catégories. La liste réellement
appliquée est stockée par utilisateur (`allowed_categories`) : on peut donc donner à
une personne un droit plus fin que son rôle, sans changer le code.
"""
from collections.abc import Iterable

CATEGORIES = ("HR", "IT", "Finance", "Projects", "General")

# Un rôle ne donne jamais plus que les catégories ci-dessous.
ROLE_CATEGORIES: dict[str, frozenset[str]] = {
    "admin": frozenset(CATEGORIES),
    "hr": frozenset({"HR", "General"}),
    "finance": frozenset({"Finance", "Projects", "General"}),
    "it": frozenset({"IT", "General"}),
    "employee": frozenset({"General"}),
}
ROLES = tuple(ROLE_CATEGORIES)
_CATEGORIES_BY_CASEFOLD = {category.casefold(): category for category in CATEGORIES}
_ROLES_BY_CASEFOLD = {role.casefold(): role for role in ROLES}


def normalize_role(value: str) -> str:
    """Rôle canonique, ou ValueError avec la liste des rôles acceptés."""
    role = str(value or "").strip().casefold()
    if role not in _ROLES_BY_CASEFOLD:
        raise ValueError(f"Rôle inconnu : {value!r}. Rôles : {', '.join(ROLES)}.")
    return _ROLES_BY_CASEFOLD[role]


def categories_for_role(role: str) -> frozenset[str]:
    """Catégories par défaut d'un rôle (sans surcharge utilisateur)."""
    return ROLE_CATEGORIES[normalize_role(role)]


def normalize_categories(values: Iterable[str] | str | None) -> frozenset[str]:
    """Normalise une liste de catégories (ou « HR,General ») et refuse tout nom inconnu."""
    if values is None:
        return frozenset()
    if isinstance(values, str):
        values = values.split(",")
    categories: set[str] = set()
    for value in values:
        key = str(value).strip().casefold()
        if not key:
            continue
        if key not in _CATEGORIES_BY_CASEFOLD:
            raise ValueError(f"Catégorie inconnue : {value!r}. Catégories : {', '.join(CATEGORIES)}.")
        categories.add(_CATEGORIES_BY_CASEFOLD[key])
    return frozenset(categories)
