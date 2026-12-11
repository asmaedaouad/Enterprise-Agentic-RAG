"""Point d'entrée unique : fichier -> segments, quel que soit le format (PDF ou Excel).
Chaque format a son extracteur ; ensuite le découpage est le même."""
from pathlib import Path

from src.ingestion.chunking import Chunk, chunk_pages
from src.ingestion.cleaning import clean_pages
from src.ingestion.extraction import extract_pdf
from src.ingestion.extraction_excel import extract_excel

SUPPORTED_FORMATS = (".pdf", ".xlsx")
EXCEL_CHUNK_TOKENS = 250      # ~1 à 2 lignes de tableau par segment
EXCEL_OVERLAP = 0.0           # pas de chevauchement : répéter une ligne de tableau n'apporte rien


class UnsupportedFormatError(ValueError):
    pass


def build_chunks(path: str | Path, document_id: str, title: str) -> list[Chunk]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = clean_pages(extract_pdf(path))          # en-têtes / pieds de page : propre aux PDF
        return chunk_pages(pages, document_id, title, source_type="pdf")
    if suffix == ".xlsx":
        pages = extract_excel(path)
        return chunk_pages(pages, document_id, title, size=EXCEL_CHUNK_TOKENS, overlap_ratio=EXCEL_OVERLAP,
                           source_type="xlsx")
    raise UnsupportedFormatError(f"Format {suffix or '?'} non pris en charge (PDF et XLSX seulement).")
