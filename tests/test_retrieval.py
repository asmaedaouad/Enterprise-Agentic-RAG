"""Retrieval et mesure : sans PostgreSQL ni Ollama (faux embedder, faux moteur de recherche)."""
import pytest
from helpers import DOCS
from test_ingestion_indexing import FakeEmbedder

from scripts.eval_retrieval import evaluate
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import build_chunks
from src.retrieval.retriever import retrieve

NAMES = {"d1": "A.pdf", "d2": "B.pdf", "d3": "C.pdf"}


def _hits(*pairs):
    return [{"document_id": d, "score": s} for d, s in pairs]


def Q(id_, sources, category="simple"):
    return {"id": id_, "category": category, "question": f"question {id_}", "source_documents": sources,
            "answerable": bool(sources)}


def test_evaluate_rangs_et_rappel():
    fake = {"question q1": _hits(("d1", .8), ("d1", .7), ("d2", .6)),         # bon document en tete
            "question q2": _hits(("d3", .7), ("d2", .6)),                       # bon document en 2e position
            "question q3": _hits(("d3", .5)),                                   # 1 bon document sur 2
            "question q4": _hits(("d3", .4)),                                   # raté
            "question q5": _hits(("d2", .55), ("d1", .5))}                      # sans réponse
    qs = [Q("q1", ["A.pdf"]), Q("q2", ["B.pdf"]), Q("q3", ["C.pdf", "A.pdf"], "multi"), Q("q4", ["A.pdf"]),
          Q("q5", [])]
    result = evaluate(qs, lambda q, k: fake[q], NAMES, k=5)
    rows = {r["id"]: r for r in result["rows"]}
    assert rows["q1"]["first_rank"] == 1 and rows["q1"]["all_found"]
    assert rows["q2"]["first_rank"] == 2
    assert rows["q3"]["recall"] == 0.5 and not rows["q3"]["all_found"]
    assert rows["q4"]["first_rank"] is None and rows["q4"]["recall"] == 0
    assert "recall" not in rows["q5"]
    s = result["summary"]
    assert (s["n_answerable"], s["any_found"], s["all_found"], s["top1"]) == (4, 3, 2, 2)
    assert s["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 1 + 0) / 4)             # q3 : bon document en rang 1
    assert s["scores_unanswerable"] == [0.55] and len(s["scores_answerable"]) == 4


def test_evaluate_documents_inconnus_gardent_leur_id():
    result = evaluate([Q("q1", ["A.pdf"])], lambda q, k: _hits(("zzz", .9)), NAMES)
    assert result["rows"][0]["found"] == ["zzz"] and result["rows"][0]["first_rank"] is None


@pytest.fixture
def store(tmp_path):
    s = VectorStore(path=tmp_path / "chroma", collection="test")
    for folder, name in (("hr", "02_Employee_Handbook"), ("it", "04_IT_Security_Policy")):
        s.add_chunks(build_chunks(DOCS / folder / f"{name}.pdf", name, name), FakeEmbedder(), category=folder.upper())
    return s


def test_retrieve_trouve_le_bon_document(store):
    hits = retrieve("how many working days of paid annual leave", k=3, mode="dense", store=store, embedder=FakeEmbedder())
    assert len(hits) == 3 and hits[0]["score"] >= hits[-1]["score"]
    assert any(h["document_id"] == "02_Employee_Handbook" and "24 working days" in h["text"] for h in hits)
    assert all("citation" in h for h in hits)


def test_retrieve_filtre_par_categorie(store):
    hits = retrieve("password", k=5, category="IT", store=store, embedder=FakeEmbedder())
    assert hits and {h["category"] for h in hits} == {"IT"}


def test_retrieve_valide_les_entrees(store):
    with pytest.raises(ValueError):
        retrieve("   ", store=store, embedder=FakeEmbedder())
    with pytest.raises(ValueError):
        retrieve("question", k=0, store=store, embedder=FakeEmbedder())
