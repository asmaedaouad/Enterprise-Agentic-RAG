from helpers import DOCS

from src.ingestion.cleaning import clean_pages, clean_text
from src.ingestion.extraction import extract_pdf

HANDBOOK = DOCS / "hr" / "02_Employee_Handbook.pdf"


def test_extraction_pages_et_titres():
    pages = extract_pdf(HANDBOOK)
    assert [p.number for p in pages] == [1, 2, 3, 4, 5, 6]
    headings = [l.text for p in pages for l in p.lines if l.level == 2]
    assert "1. Welcome and scope" in headings and "6. Working time" in headings
    assert any(l.level == 1 and l.text == "Employee Handbook" for l in pages[0].lines)


def test_extraction_depuis_bytes():
    assert len(extract_pdf(HANDBOOK.read_bytes())) == 6


def test_nettoyage_enleve_entetes_et_pieds_de_page():
    pages = clean_pages(extract_pdf(HANDBOOK))
    texts = [l.text for p in pages for l in p.lines]
    assert not any(t.startswith("AtlasTech Solutions |") for t in texts)
    assert not any("Fictional document created" in t for t in texts)
    assert any("24 working days" in t for t in texts)      # le contenu utile est conservé


def test_nettoyage_ne_modifie_pas_les_pages_d_origine():
    pages = extract_pdf(HANDBOOK)
    before = sum(len(p.lines) for p in pages)
    clean_pages(pages)
    assert sum(len(p.lines) for p in pages) == before


def test_clean_text_puces_et_espaces():
    assert clean_text("(cid:127) texte   avec\u00a0espaces ") == "• texte avec espaces"


def test_ligne_du_corps_identique_a_un_en_tete_est_conservee():
    from src.ingestion.extraction import Line, Page
    pages = [Page(n, [Line(t, n) for t in ("EN-TETE", "a", "b", "c", "d", "e", "PIED")]) for n in (1, 2, 3)]
    pages[0].lines[3] = Line("EN-TETE", 1)         # même texte qu'un en-tête, mais au milieu de la page
    textes = [[l.text for l in p.lines] for p in clean_pages(pages)]
    assert "EN-TETE" in textes[0]                  # conservé : ce n'est pas un vrai en-tête
    assert "EN-TETE" not in textes[1] and "PIED" not in textes[1]
