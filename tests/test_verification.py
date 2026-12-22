"""Phase 5B : vérification déterministe des citations, des nombres et des entités, et nettoyage du contexte outil."""
from fastapi.testclient import TestClient

from src import main
from src.agent.orchestrator import _clean_payload, _render_tool_context
from src.agent.planner import ToolCall
from src.document_management import db
from src.generation.generator import generate_answer
from src.generation.llm import LLMReply
from src.generation.prompt import AGENT_SYSTEM_PROMPT
from src.generation.verification import (canonical_number, empty_verification, extract_entities,
                                         extract_numbers, strip_citations, verify_grounding)


class FakeLLM:
    model_name, num_ctx = "faux-llm", 4096

    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, messages):
        self.calls.append(messages)
        return LLMReply(text=self.text, seconds=0.1, prompt_tokens=50, output_tokens=10)


PASSAGE = {"text": "Full-time employees receive 24 working days of paid annual leave per year. "
                   "After 5 years of service they receive one extra day. "
                   "Requests over 2 consecutive days need 10 working days of notice.",
           "citation": "Employee Handbook, p. 3, Annual leave",
           "document_id": "handbook", "title": "Employee Handbook", "section": "Annual leave",
           "page_start": 3, "page_end": 3, "source_type": "pdf", "score": 0.9}

TOOL_CONTEXT = {"tool": "aggregate", "citation": "projects.xlsx, feuille Projects, lignes 2-9",
                "document_id": "projects-doc", "title": "projects", "section": "Projects",
                "source_type": "xlsx_tool", "truncated": False,
                "text": '{"tool": "aggregate", "facts": {"value": 561500, "extreme_rows": '
                        '[{"Project Name": "Client Portal Renewal", "Actual Cost EUR": 251000}]}}'}


# --- Nombres -----------------------------------------------------------------

def test_nombres_canoniques_et_ecritures_equivalentes():
    assert canonical_number("561,500") == "561500"
    assert canonical_number("561 500") == "561500"
    assert canonical_number("4,30") == "4.3"
    assert canonical_number("09:05") == "9:5"
    assert extract_numbers("Total EUR 561,500 [1] and 561 500 [2].") == ["561500"]
    assert extract_numbers("He has 15 days [1] and 5 days [2].") == ["15", "5"]


def test_les_numeros_de_citation_ne_sont_pas_des_faits():
    assert " ".join(strip_citations("24 days [1][3] and [2, 4].").split()) == "24 days and ."
    assert extract_numbers("Answer [1] [12].") == []


def test_arrondi_decimal_accepte_mais_entier_invente_refuse():
    passages = [{"text": "The variance is 11.634% and the slip is 42 days."}]
    _, ok = verify_grounding("The variance is 11.6% [1].", passages, [], [1])
    assert ok["unsupported_numbers"] == []
    warnings, bad = verify_grounding("The variance is 12.6% and 43 days [1].", passages, [], [1])
    assert warnings == ["unsupported_number"]
    assert bad["unsupported_numbers"] == ["12.6", "43"]


# --- Entités ----------------------------------------------------------------

def test_entites_identifiants_et_noms_propres():
    text = ("Overdue: TSK-014. IA-03 is In Progress. Ravi Patel should ask Nadia Verlaine. "
            "The PDF mentions 4 December 2026.")
    entities = extract_entities(text)
    assert "TSK-014" in entities and "IA-03" in entities
    assert "Ravi Patel" in entities and "Nadia Verlaine" in entities
    assert "December" not in entities and "PDF" not in entities and "The" not in entities


def test_entites_non_soutenues_signalees():
    passages = [{"text": "Ravi Patel works on Client Portal Renewal. Tasks TSK-014 and IA-03 are open."}]
    warnings, details = verify_grounding(
        "Ravi Patel and Client Portal Renewal have TSK-014 [1]. Youssef Amrani approved it [1].", passages, [], [1])
    assert warnings == ["unsupported_entity"]
    assert details["unsupported_entities"] == ["Youssef Amrani"]


# --- Vérification complète ---------------------------------------------------

def test_reponse_soutenue_sans_avertissement():
    warnings, details = verify_grounding(
        "Employees receive 24 working days and 10 working days of notice [1].", [PASSAGE], [], [1])
    assert warnings == [] and details["checked"] is True and details["reason"] == "ok"
    assert details["cited"] == [1]


def test_nombres_et_entites_inventes_dans_une_reponse_melangee():
    llm = FakeLLM("Ravi Patel gets 99 days [1][2] and Client Portal Renewal spent EUR 561,500 [2].")
    result = generate_answer("question", [PASSAGE], tool_contexts=[TOOL_CONTEXT], llm=llm)
    assert "unsupported_number" in result["warnings"]
    verification = result["verification"]
    assert verification["checked"] is True and verification["unsupported_numbers"] == ["99"]
    assert verification["entities_checked"] == ["Ravi Patel", "Client Portal Renewal"]
    assert "Ravi Patel" in verification["unsupported_entities"] and "Client Portal Renewal" not in verification["unsupported_entities"]


def test_verification_ignoree_si_citation_invalide_absente_ou_contexte_tronque():
    llm = FakeLLM("It is 99 days [9].")
    result = generate_answer("question", [PASSAGE], llm=llm)
    assert result["warnings"] == ["invalid_citation", "no_citation"]
    assert result["verification"] == empty_verification("invalid_citation")

    result = generate_answer("question", [PASSAGE], llm=FakeLLM("It is 99 days."))
    assert result["warnings"] == ["no_citation"]
    assert result["verification"]["checked"] is False

    truncated = {**TOOL_CONTEXT, "truncated": True}
    result = generate_answer("question", [], tool_contexts=[truncated], llm=FakeLLM("It is 99 days [1]."))
    assert result["warnings"] == []
    assert result["verification"] == empty_verification("truncated_context")


def test_refus_na_pas_de_verification_ni_d_avertissement():
    result = generate_answer("question", [PASSAGE], llm=FakeLLM("NOT_FOUND"))
    assert result["refused"] is True and result["warnings"] == []
    assert result["verification"] == empty_verification("refused")


def test_prompt_agent_interdit_les_numeros_de_ligne_comme_citations():
    assert "Never use row numbers" in AGENT_SYSTEM_PROMPT


# --- Nettoyage du contexte Excel --------------------------------------------

def test_nettoyage_du_contenu_outil():
    cleaned = _clean_payload({
        "tool": "tasks_report",
        "_internal": "secret",
        "facts": {
            "as_of": "2026-12-04",
            "empty": None,
            "nothing": [],
            "notes": ["  une   note  ", "  une   note  "],
            "tasks": [{"task_id": "TSK-1", "title": "  Faire   ceci "}, {"task_id": "TSK-1", "title": "  Faire   ceci "}],
        },
    })
    assert "_internal" not in cleaned
    assert "empty" not in cleaned["facts"] and "nothing" not in cleaned["facts"]
    assert cleaned["facts"]["notes"] == ["une note"]
    assert cleaned["facts"]["tasks"] == [{"task_id": "TSK-1", "title": "Faire ceci"}]


def test_rendu_contexte_outil_est_nettoye_et_limite():
    call = ToolCall(tool="aggregate", arguments={"table": "projects", "column": "Actual Cost EUR"})
    result = {"tool": "aggregate",
              "facts": {"value": 561500, "empty": None, "duplicates": ["a", "a"],
                        "extreme_rows": [{"Project Name": "Client Portal Renewal"}]},
              "sources": [{"filename": "projects.xlsx", "sheet": "Projects", "row": 2}],
              "rows": [{"_secret": "x", "Project Name": "Client Portal Renewal"}]}
    context, truncated = _render_tool_context(call, result)
    assert truncated is False
    assert '"value": 561500' in context["text"]
    assert "empty" not in context["text"] and "_secret" not in context["text"] and '"rows"' not in context["text"]
    assert context["text"].count('"a"') == 1
    assert context["citation"].startswith("projects.xlsx, feuille Projects")


# --- Contrat API ------------------------------------------------------------

def test_api_renvoie_le_details_de_verification(monkeypatch):
    monkeypatch.setattr(main, "ensure_storage", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda: None)
    monkeypatch.setattr(main, "authenticate", lambda raw: None)
    monkeypatch.setattr(main, "answer_with_agent", lambda *a, **k: {
        "answer": "24 working days [1].", "refused": False, "sources": [], "warnings": [],
        "model": "faux-llm", "seconds": 0.1, "prompt_tokens": 10, "output_tokens": 5,
        "tools_used": [], "plan": {"use_retrieval": True, "tool_calls": [], "reason": ""},
        "tool_results": [],
        "verification": {"checked": True, "reason": "ok", "cited": [1], "numbers_checked": ["24"],
                         "unsupported_numbers": [], "entities_checked": [], "unsupported_entities": []},
    })
    principal = __import__("src.auth", fromlist=["Principal"]).Principal(
        username="test", role="admin", allowed_categories=frozenset({"General"}))
    main.app.dependency_overrides[main.require_user] = lambda: principal
    try:
        with TestClient(main.app) as client:
            response = client.post("/ask", json={"question": "How many days of annual leave?"})
    finally:
        main.app.dependency_overrides.pop(main.require_user, None)
    assert response.status_code == 200
    verification = response.json()["verification"]
    assert verification["checked"] is True and verification["unsupported_numbers"] == []
