"""Phase 4 : planificateur et orchestrateur de l'agent (sans Ollama ni PostgreSQL)."""
import pytest
from helpers import TABLES

from scripts.eval_agent import main as eval_agent_main
from scripts.eval_agent import plan_audit
from scripts.questions import load_questions
from src.agent import answer_with_agent, format_source_citation, plan_question
from src.agent import orchestrator
from src.agent.orchestrator import _render_tool_context, MAX_TOOL_CONTEXT_CHARS
from src.agent.planner import AgentPlan, ToolCall
from src.generation.llm import LLMReply
from src.tools import StructuredDataTool, ToolError

QUESTIONS = {question["id"]: question for question in load_questions("all")}


class FakeLLM:
    model_name, num_ctx = "faux-llm", 4096

    def __init__(self, text="24 working days [1].", prompt_tokens=200):
        self.text, self.prompt_tokens, self.calls = text, prompt_tokens, []

    def chat(self, messages):
        self.calls.append(messages)
        return LLMReply(text=self.text, seconds=0.5, prompt_tokens=self.prompt_tokens, output_tokens=12)


PASSAGE = {
    "text": "Requests longer than two consecutive days need at least ten working days of notice.",
    "citation": "HR Procedures, p. 3, Leave requests",
    "document_id": "hr-doc",
    "title": "HR Procedures",
    "section": "Leave requests",
    "page_start": 3,
    "page_end": 3,
    "source_type": "pdf",
    "score": 0.8,
}


@pytest.fixture(scope="module")
def tool():
    return StructuredDataTool.from_directory(TABLES)


@pytest.fixture(scope="module")
def indexed_tool():
    rows = [
        {
            "file_type": "XLSX",
            "original_filename": path.name,
            "storage_path": str(path),
            "document_id": f"doc-{path.stem}",
            "title": path.stem.title(),
        }
        for path in sorted(TABLES.glob("*.xlsx"))
    ]
    return StructuredDataTool.from_document_rows(rows)


def _retrieve_recorder():
    calls = []

    def fake_retrieve(question, k=8, category=None, mode="hybrid", store=None, embedder=None,
                      categories=None):
        calls.append({"question": question, "k": k, "category": category, "mode": mode,
                      "categories": categories})
        return [PASSAGE]

    return calls, fake_retrieve


# --- Planificateur ---------------------------------------------------------

@pytest.mark.parametrize("question_id, tools, use_retrieval", [
    ("Q06", ["leave_request_facts"], True),
    ("Q09", ["project_details"], True),
    ("Q10", ["tasks_report"], True),
    ("Q11", ["tasks_report"], False),
    ("Q12", ["aggregate", "aggregate"], False),
    ("Q13", ["tasks_report"], False),
    ("X24", ["lookup"], False),
    ("X25", ["employee_leave"], False),
    ("X26", ["lookup"], False),
])
def test_plans_des_questions_structurees(tool, question_id, tools, use_retrieval):
    plan = plan_question(QUESTIONS[question_id]["question"], tool)
    assert [call.tool for call in plan.tool_calls] == tools
    assert plan.use_retrieval is use_retrieval
    assert plan.reason


def test_plan_q06_extrait_employe_dates_et_jours(tool):
    plan = plan_question(QUESTIONS["Q06"]["question"], tool)
    assert plan.tool_calls[0].arguments == {
        "employee": "Ravi Patel", "request_date": "2026-12-04",
        "start_date": "2026-12-14", "requested_days": 5,
    }


def test_plan_q12_demande_somme_et_maximum(tool):
    plan = plan_question(QUESTIONS["Q12"]["question"], tool)
    assert [call.arguments["operation"] for call in plan.tool_calls] == ["sum", "max"]
    assert all(call.arguments["column"] == "Actual Cost EUR" for call in plan.tool_calls)


def test_plan_q11_resout_le_projet_par_mots_cles_sans_alias_code_en_dur(tool):
    plan = plan_question(QUESTIONS["Q11"]["question"], tool)
    assert plan.tool_calls[0].arguments == {"project": "Security Hardening after INC-2026-0412"}
    assert plan.tool_calls[0].context_keys == ("as_of", "matching_tasks", "not_done", "by_status")


def test_plan_reference_explicite_et_lookup_projet(tool):
    explicit = plan_question("What is the status of action IA-03?", tool)
    assert explicit.tool_calls[0].tool == "tasks_report"
    assert explicit.tool_calls[0].arguments == {"source_reference": "IA-03"}

    project = plan_question(QUESTIONS["X24"]["question"], tool)
    assert project.tool_calls[0].arguments == {
        "table": "projects", "filters": {"Project Name": "Cloud Backup Migration"}, "limit": 1,
    }


def test_plan_question_francaise_de_conge(tool):
    question = ("Si Ravi Patel dépose une demande le 4 décembre 2026 pour 5 jours de congé "
                "à partir du 14 décembre 2026, a-t-il assez de solde ?")
    plan = plan_question(question, tool)
    assert [call.tool for call in plan.tool_calls] == ["leave_request_facts"]
    assert plan.tool_calls[0].arguments["request_date"] == "2026-12-04"
    assert plan.tool_calls[0].arguments["start_date"] == "2026-12-14"
    assert plan.tool_calls[0].arguments["requested_days"] == 5


def test_plans_du_jeu_base_et_extra_sont_exactement_les_questions_structurees(tool):
    base_ids = {question_id for question_id, question in QUESTIONS.items()
                if question_id.startswith("Q") and plan_question(question["question"], tool).tool_calls}
    extra_ids = {question_id for question_id, question in QUESTIONS.items()
                 if question_id.startswith("X") and plan_question(question["question"], tool).tool_calls}
    assert base_ids == {"Q06", "Q09", "Q10", "Q11", "Q12", "Q13"}
    assert extra_ids == {"X24", "X25", "X26"}


@pytest.mark.parametrize("question_id", ["Q01", "Q02", "Q03", "Q04", "Q05", "Q07", "Q08", "Q14", "Q15",
                                         "Q16", "Q20", "X01", "X07", "X21", "X27"])
def test_les_questions_documentaires_restent_en_retrieval_seul(tool, question_id):
    plan = plan_question(QUESTIONS[question_id]["question"], tool)
    assert plan.tool_calls == ()
    assert plan.use_retrieval is True


def test_plans_sans_outil_ne_cassent_pas_les_questions_documentaires():
    plan = plan_question(QUESTIONS["Q01"]["question"], None)
    assert plan.tool_calls == () and plan.use_retrieval is True


# --- Citations et contexte d'outil -----------------------------------------

def test_format_source_citation_regroupe_les_lignes_contigues():
    sources = [
        {"filename": "projects.xlsx", "sheet": "Projects", "row": 2},
        {"filename": "projects.xlsx", "sheet": "Projects", "row": 3},
        {"filename": "projects.xlsx", "sheet": "Projects", "row": 4},
        {"filename": "projects.xlsx", "sheet": "Projects", "row": 9},
    ]
    assert format_source_citation(sources) == "projects.xlsx, feuille Projects, lignes 2-4, 9"
    assert format_source_citation([]) == "outil Excel"


def test_rendu_contexte_filtre_les_faits_et_garde_les_lignes_lookup():
    call = ToolCall(tool="tasks_report", arguments={"project": "X"},
                    context_keys=("as_of", "not_done"))
    result = {
        "tool": "tasks_report",
        "facts": {"as_of": "2026-12-04", "not_done": [{"task_id": "TSK-1"}], "overdue": [{"task_id": "X"}]},
        "rows": [{"Task ID": "TSK-1"}],
        "sources": [{"filename": "tasks.xlsx", "sheet": "Tasks", "row": 5,
                     "citation": "tasks.xlsx, feuille Tasks, ligne 5", "document_id": "doc-tasks",
                     "title": "Tasks"}],
        "notes": ["note"],
    }
    context, truncated = _render_tool_context(call, result)
    assert truncated is False
    assert '"as_of": "2026-12-04"' in context["text"]
    assert '"overdue"' not in context["text"]
    assert '"rows"' not in context["text"]
    assert context["citation"] == "tasks.xlsx, feuille Tasks, ligne 5"
    assert context["document_id"] == "doc-tasks"
    assert context["source_type"] == "xlsx_tool"

    lookup = ToolCall(tool="lookup", arguments={"table": "projects"})
    lookup_result = {
        "tool": "lookup", "facts": {"count": 1},
        "rows": [{"Project Manager Name": "Clara Nguyen"}],
        "sources": [{"filename": "projects.xlsx", "sheet": "Projects", "row": 3}],
    }
    lookup_context, _ = _render_tool_context(lookup, lookup_result)
    assert "Clara Nguyen" in lookup_context["text"]


# --- Orchestrateur ---------------------------------------------------------

def test_plan_outil_seul_n_appelle_pas_le_retrieval(monkeypatch, indexed_tool):
    def forbidden(*args, **kwargs):
        raise AssertionError("le retrieval ne doit pas être appelé pour un plan outil seul")

    monkeypatch.setattr(orchestrator, "retrieve", forbidden)
    llm = FakeLLM("Total: EUR 561,500 [1]. Top project: Client Portal Renewal, EUR 251,000 [2].")
    res = answer_with_agent(QUESTIONS["Q12"]["question"], llm=llm, tool=indexed_tool)
    assert res["passages"] == [] and res["n_passages"] == 0
    assert res["tools_used"] == ["aggregate"]
    assert res["warnings"] == [] and res["refused"] is False
    assert [source["n"] for source in res["sources"]] == [1, 2]
    assert all(source["source_type"] == "xlsx_tool" for source in res["sources"])
    assert all(source["document_id"] == "doc-projects" for source in res["sources"])
    assert [result["facts"]["value"] for result in res["tool_results"]] == [561500, 251000]
    assert "Outil structuré Excel" in llm.calls[0][1]["content"]
    assert "561500" in llm.calls[0][1]["content"]
    assert "Additional rules for verified Excel tool results" in llm.calls[0][0]["content"]


def test_plan_hybride_combine_passage_et_outil_dans_les_citations(monkeypatch, indexed_tool):
    calls, fake_retrieve = _retrieve_recorder()
    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    llm = FakeLLM("He has 15 days remaining [1] and only 5 working days of notice [2].")
    res = answer_with_agent(QUESTIONS["Q06"]["question"], k=3, mode="dense", llm=llm, tool=indexed_tool)
    assert calls and calls[0]["k"] == 3 and calls[0]["mode"] == "dense"
    assert res["n_passages"] == 1 and res["tools_used"] == ["leave_request_facts"]
    assert res["warnings"] == []
    assert [source["n"] for source in res["sources"]] == [1, 2]
    assert res["sources"][0]["source_type"] == "pdf"
    assert res["sources"][1]["source_type"] == "xlsx_tool"
    assert res["sources"][1]["tool"] == "leave_request_facts"
    assert res["sources"][1]["document_id"] == "doc-employees"
    assert "employees.xlsx" in res["sources"][1]["citation"]
    user_message = llm.calls[0][1]["content"]
    assert "[2] Outil structuré Excel — employees.xlsx" in user_message
    assert '"remaining_days": 15' in user_message


def test_outil_en_erreur_est_signale_et_repli_retrieval(monkeypatch):
    calls, fake_retrieve = _retrieve_recorder()
    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)

    class BrokenTool:
        def lookup(self, *args, **kwargs):
            raise ToolError("classeur illisible")

        def aggregate(self, *args, **kwargs):
            raise ToolError("agrégation impossible")

    llm = FakeLLM("Total EUR 561,500 [1].")
    res = answer_with_agent(QUESTIONS["Q12"]["question"], llm=llm, tool=BrokenTool())
    assert calls
    assert res["warnings"] == ["tool_error", "unsupported_number"]
    assert res["verification"]["unsupported_numbers"] == ["561500"]
    assert res["tools_used"] == [] and res["tool_results"][0]["status"] == "error"
    assert "agrégation impossible" in res["tool_results"][0]["error"]
    assert res["sources"][0]["source_type"] == "pdf"
    assert res["plan"]["tool_calls"]


def test_outil_indisponible_est_signale_et_repli_retrieval(monkeypatch):
    calls, fake_retrieve = _retrieve_recorder()
    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    llm = FakeLLM("Total EUR 561,500 [1].")
    res = answer_with_agent(QUESTIONS["Q12"]["question"], llm=llm, tool_loader=lambda *_: None)
    assert calls and res["warnings"] == ["tool_unavailable", "unsupported_number"]
    assert res["tools_used"] == [] and res["tool_results"][0]["status"] == "unavailable"


def test_contexte_outil_tronque_est_signale(monkeypatch, indexed_tool):
    monkeypatch.setattr(orchestrator, "retrieve", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("pas de retrieval")))
    monkeypatch.setattr(orchestrator, "MAX_TOOL_CONTEXT_CHARS", 120)
    llm = FakeLLM("Total EUR 561,500 [1].")
    res = answer_with_agent(QUESTIONS["Q12"]["question"], llm=llm, tool=indexed_tool)
    assert "tool_context_truncated" in res["warnings"]
    assert res["warnings"] == ["tool_context_truncated"]
    assert res["tool_contexts"][0]["truncated"] is True
    assert res["tool_contexts"][0]["text"].endswith("…[tronqué]")
    assert res["tool_results"][0]["truncated"] is True


def test_reponse_sans_citation_d_outil_est_signalee(monkeypatch, indexed_tool):
    monkeypatch.setattr(orchestrator, "retrieve", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("pas de retrieval")))
    llm = FakeLLM("The total actual cost is EUR 561500 and 251000.")
    res = answer_with_agent(QUESTIONS["Q12"]["question"], llm=llm, tool=indexed_tool)
    assert res["warnings"] == ["no_citation", "tool_not_cited"]
    assert res["sources"] == []


def test_refus_avec_outil_garde_tools_used_et_ne_signale_pas_tool_not_cited(monkeypatch, indexed_tool):
    monkeypatch.setattr(orchestrator, "retrieve", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("pas de retrieval")))
    llm = FakeLLM("NOT_FOUND")
    res = answer_with_agent(QUESTIONS["Q12"]["question"], llm=llm, tool=indexed_tool)
    assert res["refused"] is True and res["sources"] == []
    assert res["tools_used"] == ["aggregate"]
    assert res["warnings"] == []


def test_question_documentaire_garde_le_comportement_retrieval(monkeypatch, indexed_tool):
    calls, fake_retrieve = _retrieve_recorder()
    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    llm = FakeLLM("At least 14 characters [1].")
    res = answer_with_agent(QUESTIONS["Q02"]["question"], llm=llm, tool=indexed_tool)
    assert calls and res["tools_used"] == []
    assert res["plan"]["tool_calls"] == [] and res["plan"]["use_retrieval"] is True
    assert res["warnings"] == ["unsupported_number"] and res["sources"][0]["source_type"] == "pdf"


def test_question_invalide_est_refusee_avant_outil_ou_retrieval():
    with pytest.raises(ValueError):
        answer_with_agent("   ", tool=None, tool_loader=lambda *_: None)


def test_chargeur_d_outil_qui_echoue_est_tolere(monkeypatch):
    calls, fake_retrieve = _retrieve_recorder()
    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)

    def broken_loader(*_):
        raise RuntimeError("PostgreSQL indisponible")

    llm = FakeLLM("At least 14 characters [1].")
    res = answer_with_agent(QUESTIONS["Q02"]["question"], llm=llm, tool_loader=broken_loader)
    assert calls and res["warnings"] == ["unsupported_number"]


# --- Évaluation déterministe des plans -------------------------------------

def test_audit_des_plans_sur_tout_le_jeu(tool):
    checks = plan_audit(list(QUESTIONS.values()), tool)
    assert len(checks) == 51
    assert all(check["passed"] for check in checks)
    assert sum(bool(check["expected_tools"]) for check in checks) == 9


def test_eval_agent_plan_only_ecrit_un_rapport_et_ne_l_ecrase_pas(tmp_path, capsys):
    report_path = tmp_path / "plans.json"
    assert eval_agent_main(["--plan-only", "--set", "base", "--out", str(report_path)]) == 0
    first = report_path.read_bytes()
    import json
    payload = json.loads(first)
    assert payload["summary"]["checks_total"] == 20 and payload["summary"]["ok"] is True
    assert payload["meta"]["llm_used"] is False

    assert eval_agent_main(["--plan-only", "--set", "base", "--out", str(report_path)]) == 1
    assert report_path.read_bytes() == first
    assert "aucun écrasement" in capsys.readouterr().out
