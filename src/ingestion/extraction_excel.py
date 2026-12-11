"""Extraction des fichiers Excel (.xlsx) vers la même structure que les PDF (Page / Line).
Chaque feuille devient une « page » (numéro = position de la feuille) et chaque ligne du tableau devient
une phrase autonome :  « [Projects] Project ID: PRJ-2026-006; Project Name: Client Portal Renewal; ... »
Ainsi le nettoyage, le découpage et les embeddings restent les mêmes que pour les PDF.

Limite : ça convient aux questions de recherche (« pourquoi ce projet est-il Red ? »). Les calculs
(totaux, tâches en retard, classements) seront faits plus tard avec pandas, pas par la recherche de texte."""
import datetime
import io
from pathlib import Path

import openpyxl

from src.ingestion.extraction import Line, Page


def _format(value) -> str | None:
    """Texte lisible d'une cellule ; None si la cellule est vide."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 10 else f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value).strip()


def extract_excel(source: bytes | str | Path) -> list[Page]:
    """Retourne une Page par feuille non vide. `source` = contenu (bytes) ou chemin du fichier."""
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    workbook = openpyxl.load_workbook(handle, data_only=True, read_only=True)   # data_only : valeurs calculées
    pages: list[Page] = []
    for number, sheet in enumerate(workbook.worksheets, start=1):
        rows = [r for r in sheet.iter_rows(values_only=True) if any(c is not None for c in r)]
        if not rows:
            continue
        page = Page(number=number)
        page.lines.append(Line(sheet.title, number, is_heading=True, level=2))      # début de section
        width = max(len(r) for r in rows)
        if width <= 2:
            # feuille « Notes » (clé / valeur) : une ligne « clé: valeur » par ligne
            for row in rows:
                key, value = _format(row[0]), _format(row[1]) if len(row) > 1 else None
                if key and value:
                    page.lines.append(Line(f"[{sheet.title}] {key}: {value}", number))
        else:
            header = [_format(c) for c in rows[0]]
            for row in rows[1:]:
                fields = [f"{h}: {v}" for h, c in zip(header, row) if h and (v := _format(c)) is not None]
                if fields:
                    page.lines.append(Line(f"[{sheet.title}] " + "; ".join(fields), number))
        pages.append(page)
    workbook.close()
    return pages
