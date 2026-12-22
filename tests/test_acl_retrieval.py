"""Phase 5A : l'ACL s'applique dans le retrieval (dense + BM25) et dans l'outil Excel."""
import pytest
from helpers import TABLES
from test_ingestion_indexing import FakeEmbedder

from src.agent import orchestrator
from src.agent.orchestrator import (_load_tool_from_db, answer_with_agent, rows_for_categories,
                                    tool_call_categories)
from src.agent.planner import ToolCall
from src.document_management import db
from src.generation.llm import LLMReply
from src.ingestion.chunking import Chunk
from src.ingestion.indexing import VectorStore
from src.retrieval.hybrid import hybrid_search
from src.retrieval.retriever import retrieve
from src.tools import StructuredDataTool

QUESTION = "How many days of paid annual leave do I get?"


class FakeLLM:
    model_name, num_ctx = "faux-llm", 4096

    def __init__(self, text="The total actual cost is EUR 561,500 [1]."):
        self.text = text
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return LLMReply(text=self.text, seconds=0.25, prompt_tokens=12, output_tokens=7)


def _chunk(chunk_id, document_id, title, text):
    return Chunk(chunk_id=chunk_id, document_id=document_id, title=title, section="Section",
                 page_start=1, page_end=1, chunk_index=0, text=text, n_tokens=len(text.split()))


@pytest.fixture
def store(tmp_path):
    store = VectorStore(path=tmp_path / "chroma", collection="acl")
    items = [
        ("hr-1", "hr-doc", "HR Handbook", "Employees receive 24 working days of paid annual leave.", "HR"),
        ("it-1", "it-doc", "IT Policy", "IT security approves remote access and annual leave VPN tokens.", "IT"),
        ("fin-1", "fin-doc", "Finance Policy", "Hotel and travel expenses are reimbursed after approval.", "Finance"),
        ("gen-1", "gen-doc", "Company Profile", "AtlasTech Solutions is a fictional company for annual leave tests.", "General"),
    ]
    for chunk_id, document_id, title, text, category in items:
        store.add_chunks([_chunk(chunk_id, document_id, title, text)], FakeEmbedder(), category=category)
    return store


# --- Retrieval dense et hybride -------------------------------------------

@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_retrieval_dense_et_hybride_respectent_les_categories(store, mode):
    hits = retrieve("IT security approves annual leave", k=4, mode=mode, store=store,
                    embedder=FakeEmbedder(), categories={"HR"})
    assert hits and {hit["category"] for hit in hits} == {"HR"}
    assert all(hit["document_id"] == "hr-doc" for hit in hits)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_retrieval_sans_restriction_voit_toutes_les_categories(store, mode):
    hits = retrieve("IT security approves annual leave", k=4, mode=mode, store=store,
                    embedder=FakeEmbedder())
    assert {hit["category"] for hit in hits} >= {"IT", "HR"}


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_retrieval_categories_vides_ne_renvoie_rien(store, mode):
    assert retrieve(QUESTION, k=4, mode=mode, store=store, embedder=FakeEmbedder(), categories=set()) == []


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_le_parametre_category_ne_contourne_pas_l_acl(store, mode):
    assert retrieve(QUESTION, k=4, category="IT", mode=mode, store=store,
                    embedder=FakeEmbedder(), categories={"HR"}) == []
    hits = retrieve(QUESTION, k=4, category="HR", mode=mode, store=store,
                    embedder=FakeEmbedder(), categories={"HR", "General"})
    assert hits and {hit["category"] for hit in hits} == {"HR"}


def test_les_deux_moities_du_hybride_filtrent(store):
    # « IT security » est un terme exact : BM25 le classerait premier sans le filtre de catégorie.
    hits = hybrid_search(store, "IT security approves annual leave VPN", embedder=FakeEmbedder(), k=4,
                         categories={"HR", "General"})
    assert hits and {hit["category"] for hit in hits} <= {"HR", "General"}
    assert not any(hit["document_id"] == "it-doc" for hit in hits)


# --- ACL de l'outil Excel -------------------------------------------------

def test_rows_for_categories_filtre_les_lignes_documents():
    rows = [{"document_id": "a", "category": "HR"}, {"document_id": "b", "category": "IT"},
            {"document_id": "c", "category": "General"}]
    assert [row["document_id"] for row in rows_for_categories(rows, {"HR"})] == ["a"]
    assert [row["document_id"] for row in rows_for_categories(rows, None)] == ["a", "b", "c"]
    assert rows_for_categories(rows, set()) == []


def test_chargement_de_l_outil_filtre_les_classeurs(monkeypatch):
    rows = [
        {"file_type": "XLSX", "original_filename": "employees.xlsx", "storage_path": str(TABLES / "employees.xlsx"),
         "category": "HR", "document_id": "doc-hr", "title": "employees"},
        {"file_type": "XLSX", "original_filename": "projects.xlsx", "storage_path": str(TABLES / "projects.xlsx"),
         "category": "Projects", "document_id": "doc-p", "title": "projects"},
        {"file_type": "XLSX", "original_filename": "tasks.xlsx", "storage_path": str(TABLES / "tasks.xlsx"),
         "category": "Projects", "document_id": "doc-t", "title": "tasks"},
    ]
    monkeypatch.setattr(db, "list_documents", lambda: rows)
    assert _load_tool_from_db({"HR"}).describe_sources()["facts"]["tables"] == ["employees"]
    assert _load_tool_from_db({"Projects"}).describe_sources()["facts"]["tables"] == ["projects", "tasks"]
    assert _load_tool_from_db({"IT"}) is None
    assert _load_tool_from_db(None).describe_sources()["facts"]["tables"] == ["employees", "projects", "tasks"]


def test_tool_call_categories_determine_les_classeurs():
    assert tool_call_categories(ToolCall("aggregate", {"table": "projects"})) == frozenset({"Projects"})
    assert tool_call_categories(ToolCall("leave_request_facts", {})) == frozenset({"HR"})
    assert tool_call_categories(ToolCall("tasks_report", {})) == frozenset({"Projects"})
    assert "__unknown__" in tool_call_categories(ToolCall("outil_inconnu", {}))


def test_appel_outil_interdit_est_refuse_avec_repli_retrieval(monkeypatch):
    tool = StructuredDataTool.from_directory(TABLES)
    captured = {}

    def fake_retrieve(question, **kwargs):
        captured.update(kwargs)
        return [{
            "n": 1, "text": "Project costs are tracked in the project workbook.", "score": 0.8,
            "citation": "Project Review, p. 1, Costs", "document_id": "review", "title": "Project Review",
            "section": "Costs", "page_start": 1, "page_end": 1, "source_type": "pdf",
        }]

    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    llm = FakeLLM()
    result = answer_with_agent(
        "What is the total actual cost across the listed projects?",
        llm=llm, tool=tool, allowed_categories={"IT"},
    )
    assert result["plan"]["tool_calls"] and result["tools_used"] == []
    assert result["tool_results"][0]["status"] == "forbidden"
    assert "tool_forbidden" in result["warnings"]
    assert captured["categories"] == {"IT"}
    assert result["sources"] and result["sources"][0]["source_type"] == "pdf"
    assert llm.calls
