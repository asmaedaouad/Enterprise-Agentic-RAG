"""Outils utilisés uniquement par les tests du dataset."""
import re
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "documents"
TABLES = ROOT / "data" / "structured_data"


def page_texts(path):
    """Texte de chaque page, sans en-tête ni pied de page."""
    with pdfplumber.open(path) as pdf:
        return ["\n".join(line for line in (page.extract_text() or "").split("\n")
                          if not re.match(r"(AtlasTech Solutions\s+\||Fictional document)", line))
                for page in pdf.pages]
