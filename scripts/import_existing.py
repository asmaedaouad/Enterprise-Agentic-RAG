"""Importe les documents déjà présents dans data/documents/.
Usage : python -m scripts.import_existing
Ne touche pas à data/evaluation/ ni à employees.xlsx (à ne pas indexer)."""
from src.config import BASE_DIR
from src.document_management import db
from src.document_management.upload import process_upload
from src.document_management.validation import ValidationError

if __name__ == "__main__":
    db.init_db()
    for path in sorted((BASE_DIR / "data" / "documents").rglob("*")):
        if not path.is_file():
            continue
        try:
            d = process_upload(path.name, path.read_bytes())
            print(f"OK       {path.name:34} {d['category']:9} v{d['version']:5} {d['document_date']}  {d['title']}")
        except ValidationError as exc:
            print(f"IGNORÉ   {path.name:34} {exc.message}")
