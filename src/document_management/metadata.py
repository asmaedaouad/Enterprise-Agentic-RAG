"""Étapes 4 et 5 : identifiant unique + extraction des métadonnées
(titre, version, date, type de document). La catégorie est dans categorization.py."""
import hashlib
import io
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

PREVIEW_CHARS = 5000
HEAD_CHARS = 1500   # version et date se trouvent dans l'en-tête du document

# --------------------------------------------------------------------------- modèle

@dataclass
class DocumentMetadata:
    document_id: str
    original_filename: str
    storage_path: str            # relatif à storage/documents/, ex. originals/<uuid>.pdf
    file_type: str               # PDF, DOCX, TXT, XLSX, CSV
    file_size: int               # octets
    file_hash: str               # SHA-256
    title: str
    version: str = "1.0"
    document_date: date | None = None
    document_type: str = "Document"
    category: str = "General"
    subcategory: str | None = None
    department: str = "General"
    category_source: str = "default"    # filename_prefix | content | default | manual
    status: str = "stored"
    uploaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# --------------------------------------------------------------------------- identifiants

def new_document_id() -> str:
    """UUID : deux fichiers peuvent avoir le même nom, jamais le même id."""
    return str(uuid.uuid4())


def compute_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_filename(filename: str) -> str:
    """Garde seulement le nom (pas de chemin envoyé par le client)."""
    return Path((filename or "").replace("\\", "/")).name


# --------------------------------------------------------------------------- lecture du fichier

def extract_preview_text(data: bytes, ext: str) -> str:
    """Un extrait de texte pour les métadonnées et la catégorie (ce n'est PAS l'extraction du pipeline RAG)."""
    try:
        if ext == ".pdf":
            import pdfplumber

            with pdfplumber.open(io.BytesIO(data)) as pdf:
                return "\n".join((p.extract_text() or "") for p in pdf.pages[:3])[:PREVIEW_CHARS]
        if ext == ".docx":
            import docx

            doc = docx.Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs[:80])[:PREVIEW_CHARS]
        if ext == ".xlsx":
            import openpyxl

            wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True)
            parts = [" ".join(wb.sheetnames)]
            for row in wb[wb.sheetnames[0]].iter_rows(min_row=1, max_row=5, values_only=True):
                parts.append(" ".join(str(c) for c in row if c is not None))
            wb.close()
            return "\n".join(parts)[:PREVIEW_CHARS]
        if ext in (".txt", ".csv"):
            return data[:PREVIEW_CHARS * 2].decode("utf-8-sig", errors="ignore")[:PREVIEW_CHARS]
    except Exception:
        pass
    return ""


def extract_embedded_title(data: bytes, ext: str) -> str | None:
    """Titre enregistré dans les propriétés du fichier (PDF, DOCX, XLSX)."""
    try:
        title = None
        if ext == ".pdf":
            import pdfplumber

            with pdfplumber.open(io.BytesIO(data)) as pdf:
                title = (pdf.metadata or {}).get("Title")
        elif ext == ".docx":
            import docx

            title = docx.Document(io.BytesIO(data)).core_properties.title
        elif ext == ".xlsx":
            import openpyxl

            wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True)
            title = wb.properties.title
            wb.close()
        title = (title or "").strip()
        if len(title) >= 3 and not title.lower().startswith(("untitled", "microsoft", "sans titre")):
            return title
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- titre

_NUM_PREFIX = re.compile(r"^\d+[_\-\s]+")
_CAT_PREFIX = re.compile(r"^(HR|IT|FIN|PROJ|GEN)[_\-]", re.IGNORECASE)
_TRAILING = re.compile(r"([_\-\s]+(v?\d+(\.\d+)*|\d{4}([_\-]\d{2}){0,2}))+$", re.IGNORECASE)


def title_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    stem = _NUM_PREFIX.sub("", stem)
    stem = _CAT_PREFIX.sub("", stem)
    stem = _TRAILING.sub("", stem)
    title = re.sub(r"[_\-]+", " ", stem).strip()
    return title or Path(filename).stem


def extract_title(filename: str, embedded: str | None) -> str:
    return embedded or title_from_filename(filename)


# --------------------------------------------------------------------------- version

_VERSION_TEXT = re.compile(r"\bversion\s*[:\-]?\s*v?(\d+(?:\.\d+){0,2})\b", re.IGNORECASE)
_VERSION_NAME = re.compile(r"[_\-\s]v(\d+(?:\.\d+){0,2})(?=[_\-.\s]|$)", re.IGNORECASE)


def extract_version(filename: str, text: str) -> str:
    stem = Path(filename).stem
    for pattern, source in ((_VERSION_NAME, stem), (_VERSION_TEXT, text[:HEAD_CHARS])):
        match = pattern.search(source)
        if match:
            return match.group(1)
    return "1.0"


# --------------------------------------------------------------------------- date

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_TEXT_DATE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_NAMES})\s+((?:19|20)\d{{2}})\b", re.IGNORECASE)
_EFFECTIVE = re.compile(rf"\b(?:effective|en vigueur(?: le)?)\s+(\d{{1,2}})\s+({_MONTH_NAMES})\s+((?:19|20)\d{{2}})\b", re.IGNORECASE)
_ISO_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{2})-(\d{2})(?!\d)")
_NUM_DATE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})(?!\d)")   # jj/mm/aaaa


def _make_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def extract_date(filename: str, text: str) -> date | None:
    """Date du document : nom du fichier, puis 'Effective ...', puis première date de l'en-tête."""
    head = text[:HEAD_CHARS]
    m = _ISO_DATE.search(Path(filename).stem)
    if m and (d := _make_date(int(m[1]), int(m[2]), int(m[3]))):
        return d
    for pattern in (_EFFECTIVE, _TEXT_DATE):
        m = pattern.search(head)
        if m and (d := _make_date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))):
            return d
    m = _ISO_DATE.search(head)
    if m and (d := _make_date(int(m[1]), int(m[2]), int(m[3]))):
        return d
    m = _NUM_DATE.search(head)
    if m and (d := _make_date(int(m[3]), int(m[2]), int(m[1]))):
        return d
    return None


# --------------------------------------------------------------------------- type de document

_TYPE_RULES = [
    ("meeting", "Meeting Report"), ("minutes", "Meeting Report"), ("handbook", "Handbook"),
    ("procedure", "Procedure"), ("policy", "Policy"), ("guide", "Guide"),
    ("profile", "Profile"), ("report", "Report"), ("template", "Template"), ("invoice", "Invoice"),
]


def detect_document_type(filename: str, title: str, ext: str) -> str:
    name = re.sub(r"[_\-.]+", " ", f"{filename} {title}".lower())
    for keyword, doc_type in _TYPE_RULES:
        if re.search(rf"\b{keyword}", name):
            return doc_type
    return "Spreadsheet" if ext in (".xlsx", ".csv") else "Document"


# --------------------------------------------------------------------------- assemblage

def build_metadata(document_id: str, filename: str, ext: str, data: bytes, text: str) -> DocumentMetadata:
    name = clean_filename(filename)
    title = extract_title(name, extract_embedded_title(data, ext))
    return DocumentMetadata(
        document_id=document_id,
        original_filename=name,
        storage_path=f"originals/{document_id}{ext}",
        file_type=ext.lstrip(".").upper(),
        file_size=len(data),
        file_hash=compute_hash(data),
        title=title,
        version=extract_version(name, text),
        document_date=extract_date(name, text),
        document_type=detect_document_type(name, title, ext),
    )
