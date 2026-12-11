"""Phase 2, étape 2 : nettoyage du texte extrait.
- supprime les en-têtes et pieds de page répétés sur les pages (ex. « Page 3 of 6 ») ;
- remplace les puces mal décodées « (cid:127) » ;
- normalise les espaces."""
import re
from collections import Counter

from src.ingestion.extraction import Line, Page

_CID = re.compile(r"\(cid:\d+\)")
_SPACES = re.compile(r"[ \t\u00a0]+")
EDGE_LINES = 2          # on ne cherche les répétitions qu'aux 2 premières et 2 dernières lignes
MIN_PAGE_RATIO = 0.6    # une ligne présente sur au moins 60 % des pages est un en-tête/pied de page


def _signature(text: str) -> str:
    """« Page 3 of 6 » et « Page 4 of 6 » donnent la même signature."""
    return re.sub(r"\d+", "#", text.lower()).strip()


def clean_text(text: str) -> str:
    text = _CID.sub("•", text)
    text = _SPACES.sub(" ", text)
    return text.strip()


def find_repeated_lines(pages: list[Page]) -> set[str]:
    """Signatures des lignes répétées en haut ou en bas des pages."""
    if len(pages) < 2:
        return set()
    counts: Counter = Counter()
    for page in pages:
        edges = page.lines[:EDGE_LINES] + page.lines[-EDGE_LINES:]
        counts.update({_signature(line.text) for line in edges})
    threshold = max(2, int(len(pages) * MIN_PAGE_RATIO + 0.5))
    return {sig for sig, n in counts.items() if n >= threshold}


def clean_pages(pages: list[Page]) -> list[Page]:
    """Retourne de nouvelles pages nettoyées (les pages d'origine ne sont pas modifiées)."""
    repeated = find_repeated_lines(pages)
    cleaned: list[Page] = []
    for page in pages:
        new = Page(number=page.number)
        last = len(page.lines) - 1
        for position, line in enumerate(page.lines):
            # position (et non égalité de texte) : une ligne du corps identique à un en-tête est conservée
            edge = position < EDGE_LINES or position > last - EDGE_LINES
            if edge and _signature(line.text) in repeated:
                continue
            text = clean_text(line.text)
            if text:
                new.lines.append(Line(text, line.page, line.is_heading, line.level))
        cleaned.append(new)
    return cleaned
