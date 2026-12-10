"""Phase 2, étape 1 : extraction du texte d'un PDF page par page (EF1).
On garde le numéro de page et on repère les titres de section (police grasse et plus grande
que le corps du texte), pour pouvoir citer « document, page, section » dans les réponses."""
import io
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

HEADING_MIN_SIZE = 11.0     # le corps du texte fait ~10 pt, les titres 12,5 pt et plus
TITLE_MIN_SIZE = 15.0       # le titre du document (18 pt) = niveau 1, les sections = niveau 2


@dataclass
class Line:
    text: str
    page: int
    is_heading: bool = False
    level: int = 0               # 0 = texte, 1 = titre du document, 2 = titre de section


@dataclass
class Page:
    number: int                  # commence à 1
    lines: list[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def _is_bold(fontname: str) -> bool:
    name = (fontname or "").lower()
    return "bold" in name or "black" in name or "heavy" in name


def _heading_level(chars: list[dict]) -> int:
    """0 si la ligne est du texte normal, sinon 1 (titre du document) ou 2 (titre de section)."""
    if not chars:
        return 0
    size = max(c.get("size", 0) for c in chars)
    if size >= HEADING_MIN_SIZE and _is_bold(chars[0].get("fontname", "")):
        return 1 if size >= TITLE_MIN_SIZE else 2
    return 0


def extract_pdf(source: bytes | str | Path) -> list[Page]:
    """Retourne une liste de Page. `source` = contenu du PDF (bytes) ou chemin du fichier."""
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    pages: list[Page] = []
    with pdfplumber.open(handle) as pdf:
        for number, pdf_page in enumerate(pdf.pages, start=1):
            page = Page(number=number)
            for raw in pdf_page.extract_text_lines(return_chars=True):
                text = raw["text"].strip()
                if not text:
                    continue
                level = _heading_level(raw.get("chars", []))
                page.lines.append(Line(text=text, page=number, is_heading=level > 0, level=level))
            pages.append(page)
    return pages
