"""Génération : sans Ollama ni PostgreSQL (faux modèle de langage, faux embedder, appels réseau simulés)."""
import httpx
import pytest
from helpers import DOCS
from test_ingestion_indexing import FakeEmbedder

from scripts.eval_generation import evaluate, numbers_in
from src.generation import llm as llm_module
from src.generation.generator import (answer_question, detect_language, is_refusal, looks_like_soft_refusal,
                                      parse_citations)
from src.generation.llm import LLMError, LLMReply, OllamaLLM
from src.generation.prompt import NOT_FOUND, build_messages
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import build_chunks


class FakeLLM:
    model_name, num_ctx = "faux-llm", 4096

    def __init__(self, text="24 working days [1].", prompt_tokens=1000):
        self.text, self.prompt_tokens, self.calls = text, prompt_tokens, []

    def chat(self, messages):
        self.calls.append(messages)
        return LLMReply(text=self.text, seconds=1.5, prompt_tokens=self.prompt_tokens, output_tokens=20)


@pytest.fixture
def store(tmp_path):
    s = VectorStore(path=tmp_path / "chroma", collection="test")
    for folder, name in (("hr", "02_Employee_Handbook"), ("it", "04_IT_Security_Policy")):
        s.add_chunks(build_chunks(DOCS / folder / f"{name}.pdf", name, name), FakeEmbedder(), category=folder.upper())
    return s


# ---------- prompt ----------
def test_prompt_numerote_les_passages_et_garde_la_question_en_dernier():
    passages = [{"text": "Premier texte.", "citation": "Doc A, p. 1, Intro"}, {"text": "Second texte.", "citation": "Doc B"}]
    system, user = build_messages("Quelle est la regle ?", passages)
    assert system["role"] == "system" and NOT_FOUND in system["content"]
    assert "[1] Doc A, p. 1, Intro\nPremier texte." in user["content"] and "[2] Doc B\nSecond texte." in user["content"]
    assert user["content"].rstrip().endswith("Question: Quelle est la regle ?")


# ---------- lecture de la sortie du modèle ----------
def test_parse_citations_valides_et_invalides():
    assert parse_citations("Oui [1][3]. Aussi [2, 4].", 8) == ([1, 3, 2, 4], [])
    assert parse_citations("Texte [12] et [0] et [2] et [2]", 8) == ([2], [12, 0])
    assert parse_citations("aucune source", 8) == ([], [])


@pytest.mark.parametrize("text", ["NOT_FOUND", "NOT_FOUND.", "  not_found \n", "Answer: NOT_FOUND"])
def test_refus_reconnu(text):
    assert is_refusal(text)


def test_une_vraie_reponse_n_est_pas_un_refus():
    assert not is_refusal("24 working days [1].")
    assert not is_refusal("Voici la reponse complete. " * 10 + "NOT_FOUND")       # long texte : on garde la réponse
    assert not is_refusal("")


def test_refus_implicite_detecte_pour_la_mesure():
    assert looks_like_soft_refusal("The documents do not mention any pension scheme.")
    assert looks_like_soft_refusal("Les documents ne mentionnent pas cette information.")
    assert not looks_like_soft_refusal("Employees receive 24 days [1].")


def test_langue_de_la_question():
    assert detect_language("Combien de jours de congés ai-je ?") == "fr"
    assert detect_language("What is the minimum password length?") == "en"


# ---------- answer_question ----------
def test_reponse_avec_sources(store):
    llm = FakeLLM("Employees get 24 working days of leave [1][2].")
    res = answer_question("how many days of paid annual leave", k=3, mode="dense", llm=llm, store=store,
                          embedder=FakeEmbedder())
    assert not res["refused"] and res["warnings"] == []
    assert [s["n"] for s in res["sources"]] == [1, 2] and all(s["citation"] for s in res["sources"])
    assert res["n_passages"] == 3 and len(llm.calls) == 1
    assert "[1]" in llm.calls[0][1]["content"]                      # les passages sont bien dans le prompt


def test_je_ne_sais_pas_remplace_not_found(store):
    res = answer_question("what is the pension rate", k=3, llm=FakeLLM("NOT_FOUND"), store=store, embedder=FakeEmbedder())
    assert res["refused"] and res["sources"] == [] and "could not find" in res["answer"]
    fr = answer_question("Quel est le taux de retraite ?", k=3, llm=FakeLLM("NOT_FOUND"), store=store,
                         embedder=FakeEmbedder())
    assert fr["refused"] and "pas trouvé" in fr["answer"]


def test_reponse_sans_citation_ou_citation_inexistante_est_signalee(store):
    no_cite = answer_question("annual leave", k=3, llm=FakeLLM("24 days."), store=store, embedder=FakeEmbedder())
    assert no_cite["warnings"] == ["no_citation"] and not no_cite["refused"]
    bad = answer_question("annual leave", k=3, llm=FakeLLM("24 days [1] and 5 [9]."), store=store, embedder=FakeEmbedder())
    assert bad["warnings"] == ["invalid_citation"] and [s["n"] for s in bad["sources"]] == [1]


def test_fenetre_pleine_est_signalee(store):
    res = answer_question("annual leave", k=3, llm=FakeLLM("24 days [1].", prompt_tokens=4096), store=store,
                          embedder=FakeEmbedder())
    assert "context_full" in res["warnings"]


def test_index_vide_ne_appelle_pas_le_modele(tmp_path):
    llm = FakeLLM()
    empty = VectorStore(path=tmp_path / "vide", collection="vide")
    res = answer_question("anything", llm=llm, store=empty, embedder=FakeEmbedder())
    assert res["refused"] and llm.calls == []


def test_question_vide_refusee(store):
    with pytest.raises(ValueError):
        answer_question("   ", llm=FakeLLM(), store=store, embedder=FakeEmbedder())


# ---------- client Ollama (réseau simulé) ----------
class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status_code, payload or {}, text

    def json(self):
        return self._payload


def test_ollama_llm_envoie_les_bons_reglages(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen.update(url=url, body=json, timeout=timeout)
        return FakeResponse(payload={"message": {"content": " Rabat [1] "}, "prompt_eval_count": 321, "eval_count": 7})

    monkeypatch.setattr(llm_module.httpx, "post", fake_post)
    reply = OllamaLLM(model_name="mistral:7b", num_ctx=4096).chat([{"role": "user", "content": "x"}])
    assert (reply.text, reply.prompt_tokens, reply.output_tokens) == ("Rabat [1]", 321, 7)
    assert seen["url"].endswith("/api/chat") and seen["body"]["stream"] is False
    assert seen["body"]["options"]["temperature"] == 0 and seen["body"]["options"]["num_ctx"] == 4096


@pytest.mark.parametrize("handler, expected", [
    (lambda *a, **k: FakeResponse(404), "ollama pull"),
    (lambda *a, **k: FakeResponse(500, text="boom"), "500"),
    (lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("x")), "Ollama ne répond pas"),
    (lambda *a, **k: (_ for _ in ()).throw(httpx.ReadTimeout("x")), "LLM_TIMEOUT"),
])
def test_ollama_llm_erreurs_claires(monkeypatch, handler, expected):
    monkeypatch.setattr(llm_module.httpx, "post", handler)
    with pytest.raises(LLMError, match=expected):
        OllamaLLM().chat([{"role": "user", "content": "x"}])


# ---------- mesure ----------
def test_numbers_in_normalise_les_ecritures():
    assert numbers_in("EUR 8,000 on EUR 185,000 is 4.3%") == {"8000", "185000", "4.3"}
    assert numbers_in("8 000 euros, 4,3 %, 24 jours") == {"8000", "4.3", "24"}


def _q(id_, answerable, sources, expected="24 days"):
    return {"id": id_, "category": "simple" if answerable else "unanswerable", "question": f"q {id_}",
            "expected_answer": expected, "source_documents": sources, "answerable": answerable}


def _res(answer, refused=False, doc=None, warnings=(), raw=None):
    return {"answer": answer, "raw": raw if raw is not None else answer, "refused": refused, "warnings": list(warnings),
            "sources": [{"n": 1, "document_id": doc, "citation": "c", "score": .5}] if doc else [],
            "seconds": 10.0, "prompt_tokens": 100, "output_tokens": 5}


def test_evaluate_compte_refus_inventions_et_citations():
    questions = [_q("a1", True, ["A.pdf"]), _q("a2", True, ["A.pdf", "B.pdf"], "10 and 20"), _q("a3", True, ["A.pdf"]),
                 _q("u1", False, []), _q("u2", False, []), _q("u3", False, [])]
    fake = {"q a1": _res("It is 24 days [1]", doc="d1"),
            "q a2": _res("Only 10 [1]", doc="d1"),
            "q a3": _res("no info", refused=True, raw="NOT_FOUND"),
            "q u1": _res("no info", refused=True, raw="NOT_FOUND"),
            "q u2": _res("The documents do not mention it.", raw="The documents do not mention it."),
            "q u3": _res("They pay 5% [1]", doc="d1")}
    s = evaluate(questions, lambda q: fake[q], {"d1": "A.pdf"})["summary"]
    assert (s["n_answerable"], s["wrongly_refused"], s["with_citation"]) == (3, 1, 2)
    assert (s["cited_any"], s["cited_all"]) == (2, 1)
    assert (s["numbers_found"], s["numbers_expected"]) == (2, 4)       # a1 : 24 ; a2 : 10 sur {10, 20} ; a3 : 0 sur {24}
    assert (s["refused_ok"], s["soft_refusal"], s["invented"]) == (1, 1, 1)
    assert s["seconds_avg"] == 10.0
