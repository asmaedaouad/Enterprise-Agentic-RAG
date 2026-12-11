import pytest
from helpers import DOCS

from src.ingestion.chunking import MAX_TOKENS, chunk_pages, count_tokens
from src.ingestion.cleaning import clean_pages
from src.ingestion.extraction import Line, Page, extract_pdf

HANDBOOK = DOCS / "hr" / "02_Employee_Handbook.pdf"


@pytest.fixture(scope="module")
def chunks():
    pages = clean_pages(extract_pdf(HANDBOOK))
    return chunk_pages(pages, document_id="doc-1", title="Employee Handbook")


def test_taille_des_segments(chunks):
    assert chunks and all(0 < c.n_tokens <= MAX_TOKENS for c in chunks)


def test_metadonnees_et_pages(chunks):
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(1 <= c.page_start <= c.page_end <= 6 for c in chunks)
    assert all(c.document_id == "doc-1" and c.section for c in chunks)


def test_le_conge_annuel_est_dans_un_segment_cite_avec_sa_page(chunks):
    hits = [c for c in chunks if "24 working days" in c.text]
    assert hits and hits[0].page_start == 3 and "Annual leave" in hits[0].section


def test_chevauchement_dans_une_longue_section():
    lines = [Line(f"phrase numéro {i} " + "mot " * 20, 1) for i in range(60)]
    out = chunk_pages([Page(1, lines)], "d", "t", size=100, overlap_ratio=0.2)
    assert len(out) > 2
    for a, b in zip(out, out[1:]):
        assert set(a.text.splitlines()) & set(b.text.splitlines())    # lignes communes


def test_count_tokens():
    assert count_tokens("Bonjour, le monde !") == 5


def test_citation_pdf(chunks):
    hit = next(c for c in chunks if "24 working days" in c.text)
    assert hit.citation == "Employee Handbook, p. 3, 11. Annual leave"


def test_embedding_text_ajoute_le_titre_sans_toucher_au_texte(chunks):
    c = chunks[0]
    assert c.embedding_text == f"{c.title}\n{c.text}" and not c.text.startswith("Employee Handbook\nEmployee")


def test_lignes_identiques_ne_sont_pas_perdues():
    lignes = [Line("Sec", 1, True, 2)] + [Line("alpha beta " * 10, 1) for _ in range(12)]
    out = chunk_pages([Page(1, lignes)], "d", "t", size=60, overlap_ratio=0.2)
    assert out[-1].text.count("alpha beta") >= 1 and sum(c.n_tokens for c in out) >= 12 * 20


def test_pas_de_segment_fait_uniquement_de_chevauchement():
    lignes = [Line("Sec", 1, True, 2)] + [Line(f"ligne {i} " + "mot " * 20, 1) for i in range(9)]
    out = chunk_pages([Page(1, lignes)], "d", "t", size=100, overlap_ratio=0.3)
    vues = [l for c in out for l in c.text.splitlines()]
    assert all(f"ligne {i} " in " ".join(vues) for i in range(9))
    assert len(out[-1].text.splitlines()) > len(set(out[-1].text.splitlines()) & set(out[-2].text.splitlines()))
