"""Phase 2 : contrat de la route POST /ask (sans PostgreSQL ni Ollama)."""
import httpx
import pytest
from fastapi.testclient import TestClient
from helpers import DOCS
from test_ingestion_indexing import FakeEmbedder

from src import main
from src.agent import orchestrator
from src.document_management import db
from src.generation import generator
from src.generation import llm as llm_module
from src.generation.llm import LLMError, LLMReply, LLMTimeoutError, OllamaLLM
from src.ingestion import embeddings as embeddings_module
from src.ingestion import indexing
from src.ingestion.embeddings import EmbeddingError, EmbeddingTimeoutError, OllamaEmbedder
from src.ingestion.indexing import IndexMismatchError, VectorStore
from src.ingestion.loader import build_chunks
from src.retrieval import hybrid, retriever


class FakeLLM:
    model_name, num_ctx = "faux-llm", 4096

    def __init__(self, text="24 working days [1]."):
        self.text, self.calls = text, []

    def chat(self, messages):
        self.calls.append(messages)
        return LLMReply(text=self.text, seconds=0.25, prompt_tokens=123, output_tokens=7)


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def client(monkeypatch, tmp_path, fake_llm):
    store = VectorStore(path=tmp_path / "chroma", collection="ask")
    chunks = build_chunks(DOCS / "hr" / "02_Employee_Handbook.pdf", "handbook", "Employee Handbook")
    store.add_chunks(chunks, FakeEmbedder(), category="HR")

    monkeypatch.setattr(main, "ensure_storage", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda: None)
    monkeypatch.setattr(retriever, "get_store", lambda: store)
    monkeypatch.setattr(hybrid, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(indexing, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(generator, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(orchestrator, "_load_tool_from_db", lambda *_: None)
    with TestClient(main.app) as c:
        c.store = store
        c.llm = fake_llm
        yield c


QUESTION = "How many days of paid annual leave do I get?"


def test_ask_reponse_avec_sources_structurees(client, fake_llm):
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 200
    data = response.json()

    assert data["request_id"] and response.headers["X-Request-ID"] == data["request_id"]
    assert data["answer"] == "24 working days [1]."
    assert data["refused"] is False and data["warnings"] == []
    assert data["model"] == "faux-llm"
    assert (data["seconds"], data["prompt_tokens"], data["output_tokens"]) == (0.25, 123, 7)
    assert data["debug"] is None
    assert "raw" not in data and "passages" not in data

    source = data["sources"][0]
    assert source["n"] == 1 and source["document_id"] == "handbook"
    assert source["title"] == "Employee Handbook"
    assert source["section"] and isinstance(source["page_start"], int) and isinstance(source["page_end"], int)
    assert source["source_type"] == "pdf" and source["citation"].startswith("Employee Handbook, p.")
    assert isinstance(source["score"], float)
    assert len(fake_llm.calls) == 1


def test_ask_refus_du_modele(client, fake_llm):
    fake_llm.text = "NOT_FOUND"
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True and data["sources"] == []
    assert "could not find" in data["answer"] and len(fake_llm.calls) == 1


def test_ask_index_vide_refuse_sans_appeler_le_modele(client, fake_llm, monkeypatch, tmp_path):
    empty = VectorStore(path=tmp_path / "empty", collection="empty")
    monkeypatch.setattr(retriever, "get_store", lambda: empty)
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True and data["sources"] == [] and data["model"] is None
    assert fake_llm.calls == []


def test_ask_filtre_categorie_sans_passage(client, fake_llm):
    response = client.post("/ask", json={"question": QUESTION, "category": "IT"})
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True and data["sources"] == []
    assert fake_llm.calls == []


@pytest.mark.parametrize("question, code", [
    ("", "empty"),
    ("Bonjour !", "too_vague"),
    ("x" * 1001, "too_long"),
])
def test_ask_questions_invalides(client, fake_llm, question, code):
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == code and detail["message"]
    assert response.headers["X-Request-ID"] == detail["request_id"]
    assert fake_llm.calls == []


@pytest.mark.parametrize("payload", [
    {"question": QUESTION, "k": 0},
    {"question": QUESTION, "k": 21},
    {"question": QUESTION, "mode": "bm25"},
    {"question": QUESTION, "category": "Unknown"},
    {},
])
def test_ask_validation_de_la_requete(client, fake_llm, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "validation_error" and detail["errors"]
    assert response.headers["X-Request-ID"] == detail["request_id"]
    assert fake_llm.calls == []


@pytest.mark.parametrize("error, status, code", [
    (EmbeddingError("Ollama indisponible"), 503, "embedding_error"),
    (EmbeddingTimeoutError("Embeddings trop lents"), 504, "embedding_timeout"),
    (LLMError("Modèle indisponible"), 503, "llm_error"),
    (LLMTimeoutError("Modèle trop lent"), 504, "llm_timeout"),
    (IndexMismatchError("Index construit avec un autre modèle"), 503, "index_mismatch"),
])
def test_ask_erreurs_domaine(client, monkeypatch, error, status, code):
    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(main, "answer_with_agent", boom)
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == status
    detail = response.json()["detail"]
    assert detail["code"] == code and detail["message"] == str(error)
    assert response.headers["X-Request-ID"] == detail["request_id"]


def test_ask_erreur_inattendue_generique_avec_request_id(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("détail interne sensible")

    monkeypatch.setattr(main, "answer_with_agent", boom)
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["code"] == "internal_error"
    assert "détail interne sensible" not in detail["message"]
    assert response.headers["X-Request-ID"] == detail["request_id"]


def test_ask_debug_renvoie_sortie_brute_et_passages(client):
    response = client.post("/ask", json={"question": QUESTION, "k": 3, "mode": "dense", "debug": True})
    assert response.status_code == 200
    data = response.json()
    assert data["tools_used"] == []
    debug = data["debug"]
    assert debug["raw"] == "24 working days [1]."
    assert len(debug["passages"]) == 3 and all("text" in passage for passage in debug["passages"])
    assert debug["plan"]["use_retrieval"] is True and debug["plan"]["tool_calls"] == []
    assert debug["tool_results"] == []


def test_ask_avec_outil_excel_renvoie_tools_used_et_debug(client, fake_llm, monkeypatch):
    from helpers import TABLES
    from src.tools import StructuredDataTool

    tool = StructuredDataTool.from_directory(TABLES)
    monkeypatch.setattr(orchestrator, "_load_tool_from_db", lambda *_: tool)
    fake_llm.text = "The total actual cost is EUR 561,500 [1]."
    question = "What is the total actual cost across the listed projects?"
    response = client.post("/ask", json={"question": question, "debug": False})
    assert response.status_code == 200
    data = response.json()
    assert data["tools_used"] == ["aggregate"]
    assert data["debug"] is None and "plan" not in data and "tool_results" not in data
    assert data["warnings"] == []
    source = data["sources"][0]
    assert source["source_type"] == "xlsx_tool" and source["tool"] == "aggregate"
    assert source["citation"] == "projects.xlsx, feuille Projects, lignes 2-9"
    assert "Outil structuré Excel" in fake_llm.calls[0][1]["content"]

    response = client.post("/ask", json={"question": question, "debug": True})
    debug = response.json()["debug"]
    assert debug["plan"]["tool_calls"][0]["tool"] == "aggregate"
    assert debug["passages"] == []
    assert debug["tool_results"][0]["status"] == "ok"
    assert debug["tool_results"][0]["facts"]["value"] == 561500
    assert len(debug["tool_results"][0]["sources"]) == 8
    assert debug["tool_results"][0]["rows_returned"] == 8
    assert len(debug["tool_results"][0]["rows_preview"]) == 5


def test_clients_ollama_levent_des_erreurs_de_timeout_specifiques(monkeypatch):
    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("trop long")

    monkeypatch.setattr(llm_module.httpx, "post", timeout)
    with pytest.raises(LLMTimeoutError):
        OllamaLLM().chat([{"role": "user", "content": "x"}])

    monkeypatch.setattr(embeddings_module.httpx, "post", timeout)
    with pytest.raises(EmbeddingTimeoutError):
        OllamaEmbedder().embed_query("x")
