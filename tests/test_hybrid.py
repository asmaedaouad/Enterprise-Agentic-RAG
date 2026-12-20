"""BM25, fusion RRF et recherche hybride : sans PostgreSQL ni Ollama (faux embedder)."""
import pytest
from helpers import DOCS, TABLES
from test_ingestion_indexing import FakeEmbedder

from scripts.eval_retrieval import evaluate, print_comparison
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import build_chunks
from src.retrieval.bm25 import Bm25Index, tokenize
from src.retrieval.hybrid import hybrid_search, rrf_fuse
from src.retrieval.retriever import retrieve


# ---------------------------------------------------------------- BM25
def test_tokenize_identifiants_accents_et_mots_vides():
    assert {"cr-014-02", "cr", "014", "02"} <= set(tokenize("Was CR-014-02 approved?"))
    assert tokenize("Congés payés à l'étranger") == ["conges", "payes", "etranger"]
    assert "the" not in tokenize("the password") and "combien" not in tokenize("Combien de jours")


def test_bm25_le_mot_rare_domine():
    index = Bm25Index(["annual leave policy for staff", "incident INC-2026-0412 report", "leave request form"])
    assert index.search("INC-2026-0412")[0][0] == 1
    assert [i for i, _ in index.search("leave")] == [0, 2] or [i for i, _ in index.search("leave")] == [2, 0]
    assert index.search("zzzinconnu") == []                                   # aucun mot commun : aucun résultat


def test_bm25_filtre_allowed():
    index = Bm25Index(["leave rules", "leave form", "other"])
    assert [i for i, _ in index.search("leave", allowed={1})] == [1]


# ---------------------------------------------------------------- RRF
def test_rrf_un_segment_present_dans_les_deux_listes_passe_devant():
    fused = rrf_fuse(["a", "b", "c"], ["c", "d"])
    order = sorted(fused, key=lambda x: -fused[x])
    assert order[0] == "c" and set(order) == {"a", "b", "c", "d"}              # c : 3e + 1er
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)


# ---------------------------------------------------------------- hybride
@pytest.fixture(scope="module")
def store(tmp_path_factory):
    s = VectorStore(path=tmp_path_factory.mktemp("chroma"), collection="hyb")
    for path, cat in ((DOCS / "hr" / "02_Employee_Handbook.pdf", "HR"), (DOCS / "it" / "04_IT_Security_Policy.pdf", "IT"),
                      (DOCS / "meetings" / "Meeting_02_Project_Review.pdf", "Projects"),
                      (TABLES / "tasks.xlsx", "Projects")):
        s.add_chunks(build_chunks(path, path.stem, path.stem), FakeEmbedder(), category=cat)
    return s


def test_hybride_retrouve_un_identifiant(store):
    hits = hybrid_search(store, "Was change request CR-014-02 approved?", FakeEmbedder(), k=5)
    assert len(hits) == 5
    assert any("CR-014" in h["text"] for h in hits[:3])
    top = next(h for h in hits if "CR-014" in h["text"])
    assert top["bm25_rank"] is not None and 0 <= top["score"] <= 1 and top["rrf"] > 0
    assert {"text", "score", "rrf", "bm25", "dense_rank", "bm25_rank", "citation", "document_id"} <= set(top)


def test_hybride_score_cosinus_meme_pour_un_candidat_venu_de_bm25_seul(store):
    hits = hybrid_search(store, "TSK-003", FakeEmbedder(), k=5, pool=2)       # pool minuscule : BM25 apporte des nouveaux
    assert all(h["score"] is not None and -1 <= h["score"] <= 1 for h in hits)


def test_hybride_filtres_et_cas_limites(store, tmp_path):
    assert {h["category"] for h in hybrid_search(store, "password", FakeEmbedder(), k=5, category="IT")} == {"IT"}
    assert {h["document_id"] for h in hybrid_search(store, "leave", FakeEmbedder(), k=5,
                                                    document_id="02_Employee_Handbook")} == {"02_Employee_Handbook"}
    assert hybrid_search(VectorStore(path=tmp_path / "vide", collection="vide"), "x", FakeEmbedder()) == []


def test_hybride_sans_doublons_et_ordre_rrf(store):
    hits = hybrid_search(store, "annual leave days", FakeEmbedder(), k=8)
    ids = [(h["document_id"], h["chunk_index"]) for h in hits]
    assert len(ids) == len(set(ids))
    assert [h["rrf"] for h in hits] == sorted((h["rrf"] for h in hits), reverse=True)


def test_retrieve_mode_hybride_et_mode_invalide(store):
    assert len(retrieve("password length", k=3, mode="hybrid", store=store, embedder=FakeEmbedder())) == 3
    with pytest.raises(ValueError):
        retrieve("password", mode="magique", store=store, embedder=FakeEmbedder())


def test_comparaison_affichee(capsys):
    names = {"d1": "A.pdf"}
    qs = [{"id": "q1", "category": "simple", "question": "q", "source_documents": ["A.pdf"], "answerable": True}]
    good = evaluate(qs, lambda q, k: [{"document_id": "d1", "score": .9}], names)
    bad = evaluate(qs, lambda q, k: [{"document_id": "zz", "score": .5}], names)
    print_comparison(bad, good)
    out = capsys.readouterr().out
    assert "Comparaison dense / hybrid" in out and "q1  RATE" in out and "OK" in out
