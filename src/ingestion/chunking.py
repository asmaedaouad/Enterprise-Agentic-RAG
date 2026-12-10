"""Phase 2, étape 3 : découpage en segments (EF2).
Segments de 300 à 500 tokens, chevauchement de 10 à 20 %, coupés de préférence aux limites
de sections. Chaque segment garde le document, la page de début et de fin et la section."""
import re
from dataclasses import dataclass

from src.ingestion.extraction import Line, Page

CHUNK_TOKENS = 400        # taille visée
MAX_TOKENS = 500          # jamais dépassé (sauf une seule ligne plus longue)
OVERLAP_RATIO = 0.15      # 15 % de chevauchement
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_tokens(text: str) -> int:
    """Estimation simple (mots + ponctuation), sans dépendance externe.
    Remplaçable par le tokenizer du modèle d'embeddings si on veut être exact."""
    return len(_TOKEN.findall(text))


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    section: str
    page_start: int
    page_end: int
    chunk_index: int
    text: str
    n_tokens: int


def _sections(pages: list[Page]) -> list[tuple[str, list[Line]]]:
    """Regroupe les lignes par section (un titre de niveau 2 ouvre une nouvelle section)."""
    sections: list[tuple[str, list[Line]]] = []
    name, lines = "Introduction", []
    for page in pages:
        for line in page.lines:
            if line.level == 2:
                if lines:
                    sections.append((name, lines))
                name, lines = line.text, [line]
            else:
                lines.append(line)
    if lines:
        sections.append((name, lines))
    return sections


def _split_section(lines: list[Line], size: int, overlap: int) -> list[list[Line]]:
    groups: list[list[Line]] = []
    current: list[Line] = []
    tokens = 0
    for line in lines:
        n = count_tokens(line.text)
        if current and tokens + n > size:
            groups.append(current)
            tail: list[Line] = []
            tail_tokens = 0
            for prev in reversed(current):          # on reprend la fin du segment précédent
                if tail_tokens >= overlap:
                    break
                tail.insert(0, prev)
                tail_tokens += count_tokens(prev.text)
            current, tokens = tail, tail_tokens
        current.append(line)
        tokens += n
    if current and (not groups or any(l not in groups[-1] for l in current)):
        groups.append(current)
    return groups


def chunk_pages(pages: list[Page], document_id: str, title: str,
                size: int = CHUNK_TOKENS, overlap_ratio: float = OVERLAP_RATIO) -> list[Chunk]:
    """Découpe un document nettoyé en segments."""
    size = min(size, MAX_TOKENS)
    overlap = int(size * overlap_ratio)
    chunks: list[Chunk] = []
    for section, lines in _sections(pages):
        for group in _split_section(lines, size, overlap):
            text = "\n".join(line.text for line in group)
            index = len(chunks)
            chunks.append(Chunk(
                chunk_id=f"{document_id}_{index:04d}", document_id=document_id, title=title,
                section=section, page_start=min(l.page for l in group),
                page_end=max(l.page for l in group), chunk_index=index,
                text=text, n_tokens=count_tokens(text)))
    return chunks
