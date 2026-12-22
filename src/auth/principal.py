"""Identité authentifiée et décisions d'accès (Phase 5A)."""
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    """Utilisateur authentifié : le seul objet que les routes utilisent pour décider."""
    username: str
    role: str
    allowed_categories: frozenset[str]
    active: bool = True

    def can_read(self, category: str | None) -> bool:
        """Vrai si la catégorie est explicitement autorisée (jamais par défaut)."""
        return bool(category) and category in self.allowed_categories

    def can_read_any(self, categories: Iterable[str]) -> bool:
        return bool(set(categories) & self.allowed_categories)

    def as_dict(self) -> dict:
        return {
            "username": self.username,
            "role": self.role,
            "allowed_categories": sorted(self.allowed_categories),
            "active": self.active,
        }
