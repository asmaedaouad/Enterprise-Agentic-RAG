"""Calculs de dates déterministes pour les outils (aucun modèle de langage)."""
from datetime import date, datetime, timedelta


class DateError(ValueError):
    """Date absente ou invalide."""


def parse_date(value) -> date:
    """Convertit une date ISO (AAAA-MM-JJ), un date/datetime ou un Timestamp pandas en date."""
    if value is None:
        raise DateError("Date absente.")
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text or text.casefold() in ("nat", "nan", "none"):
            raise DateError("Date absente.")
        try:
            return date.fromisoformat(text)
        except ValueError as exc:
            raise DateError(f"Date invalide « {value} » (format attendu : AAAA-MM-JJ).") from exc
    raise DateError(f"Date invalide « {value!r} » (format attendu : AAAA-MM-JJ).")


def working_days_between(start, end, *, include_start: bool = False, include_end: bool = False) -> int:
    """Nombre de jours ouvrés (lundi-vendredi) entre deux dates.

    Par défaut, les deux bornes sont exclues : on compte les jours strictement après `start`
    et strictement avant `end`. Exemple : du vendredi 4 au lundi 14 décembre 2026 = 5 jours
    ouvrés (les lundis-vendredis 7 à 11 décembre).

    Les jours fériés ne sont pas modélisés : le résultat est un décompte lundi-vendredi.
    """
    start_date, end_date = parse_date(start), parse_date(end)
    if end_date <= start_date:
        raise DateError("La date de fin doit être strictement postérieure à la date de début.")
    current = start_date if include_start else start_date + timedelta(days=1)
    last = end_date if include_end else end_date - timedelta(days=1)
    count = 0
    while current <= last:
        if current.weekday() < 5:
            count += 1
        current += timedelta(days=1)
    return count
