"""Étape 2 : formats acceptés, taille et intégrité du fichier."""
import csv
import io
import zipfile
from pathlib import Path

from src.config import MAX_FILE_SIZE, MAX_FILE_SIZE_MB

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".xlsx", ".csv"}


class ValidationError(Exception):
    """Fichier refusé. status_code = code HTTP à renvoyer."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def validate_extension(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(f"Format '{ext or 'inconnu'}' non accepté. Formats acceptés : {allowed}.", 415)
    return ext


def validate_size(data: bytes) -> None:
    if len(data) == 0:
        raise ValidationError("Le fichier est vide.", 400)
    if len(data) > MAX_FILE_SIZE:
        raise ValidationError(f"Fichier trop volumineux (maximum {MAX_FILE_SIZE_MB} Mo).", 413)


def validate_integrity(data: bytes, ext: str) -> None:
    """Vérifie que le contenu correspond vraiment à l'extension et qu'il s'ouvre."""
    try:
        _CHECKERS[ext](data)
    except ValidationError:
        raise
    except Exception as exc:  # fichier corrompu ou faux format
        raise ValidationError(f"Fichier {ext} corrompu ou invalide ({type(exc).__name__}).", 422)


def validate_file(filename: str, data: bytes) -> str:
    """Lance toutes les vérifications. Retourne l'extension (ex. '.pdf')."""
    ext = validate_extension(filename)
    validate_size(data)
    validate_integrity(data, ext)
    return ext


# --- vérifications par format -------------------------------------------------

def _check_pdf(data: bytes) -> None:
    import pdfplumber

    if not data.startswith(b"%PDF"):
        raise ValidationError("Ce fichier n'est pas un vrai PDF.", 422)
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        if len(pdf.pages) == 0:
            raise ValidationError("Le PDF ne contient aucune page.", 422)


def _check_docx(data: bytes) -> None:
    import docx

    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise ValidationError("Ce fichier n'est pas un vrai DOCX.", 422)
    docx.Document(io.BytesIO(data))


def _check_xlsx(data: bytes) -> None:
    import openpyxl

    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise ValidationError("Ce fichier n'est pas un vrai XLSX.", 422)
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True)
    wb.close()


def _decode_text(data: bytes) -> str:
    if b"\x00" in data:
        raise ValidationError("Ce fichier contient des données binaires, pas du texte.", 422)
    return data.decode("utf-8-sig")  # UnicodeDecodeError -> 422 via validate_integrity


def _check_txt(data: bytes) -> None:
    if not _decode_text(data).strip():
        raise ValidationError("Le fichier texte est vide.", 422)


def _check_csv(data: bytes) -> None:
    text = _decode_text(data)
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or not any(any(cell.strip() for cell in row) for row in rows):
        raise ValidationError("Le fichier CSV est vide.", 422)


_CHECKERS = {
    ".pdf": _check_pdf,
    ".docx": _check_docx,
    ".xlsx": _check_xlsx,
    ".txt": _check_txt,
    ".csv": _check_csv,
}
