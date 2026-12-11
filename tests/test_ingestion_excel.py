import pytest
from helpers import DOCS, TABLES

from src.ingestion.chunking import MAX_TOKENS
from src.ingestion.extraction_excel import extract_excel
from src.ingestion.loader import UnsupportedFormatError, build_chunks


def test_une_page_par_feuille_avec_titre_de_section():
    pages = extract_excel(TABLES / "employees.xlsx")
    assert [p.lines[0].text for p in pages] == ["Employees", "Notes"]
    assert all(p.lines[0].level == 2 for p in pages)


def test_une_ligne_du_tableau_devient_une_phrase_autonome():
    lines = [l.text for l in extract_excel(TABLES / "employees.xlsx")[0].lines]
    assert len(lines) == 21                                   # titre + 20 employés
    nadia = next(l for l in lines if "Nadia Verlaine" in l and l.startswith("[Employees] Employee ID: ATS-001"))
    assert "Hire Date: 2015-03-02" in nadia and "Leave Remaining: 14" in nadia
    assert "None" not in nadia                                # cellules vides ignorées


def test_feuille_notes_en_cle_valeur():
    notes = [l.text for l in extract_excel(TABLES / "projects.xlsx")[1].lines]
    assert "[Notes] As-of date: 2026-12-04" in notes


def test_extraction_depuis_bytes():
    assert len(extract_excel((TABLES / "tasks.xlsx").read_bytes())) == 2


def test_segments_excel_avec_metadonnees():
    chunks = build_chunks(TABLES / "projects.xlsx", "doc-x", "projects")
    assert chunks and all(0 < c.n_tokens <= MAX_TOKENS for c in chunks)
    assert all(c.section in ("Projects", "Notes") and c.page_start == c.page_end for c in chunks)
    red = next(c for c in chunks if "Client Portal Renewal" in c.text)
    assert "RAG Status: Red" in red.text and red.section == "Projects"


def test_le_pdf_passe_toujours_par_le_meme_chemin():
    chunks = build_chunks(DOCS / "hr" / "02_Employee_Handbook.pdf", "doc-y", "Employee Handbook")
    assert any("24 working days" in c.text for c in chunks)


def test_format_non_pris_en_charge(tmp_path):
    fichier = tmp_path / "note.docx"
    fichier.write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError):
        build_chunks(fichier, "d", "t")


def test_source_type_et_citation_excel():
    c = build_chunks(TABLES / "projects.xlsx", "d", "projects")[0]
    assert c.source_type == "xlsx" and c.citation == f"projects, feuille {c.section}"
