"""Phase 3 : tests de l'outil de données structurées Excel (sans LLM, sans base)."""
import hashlib
import json
import shutil

import pandas as pd
import pytest
from helpers import TABLES

from scripts.eval_structured_tools import evaluate_checks
from scripts.eval_structured_tools import main as eval_main
from scripts.questions import load_questions
from src.tools import (DateError, StructuredDataTool, ToolInputError, parse_date,
                       working_days_between)


@pytest.fixture(scope="module")
def tool():
    return StructuredDataTool.from_directory(TABLES)


# --- Dates -----------------------------------------------------------------

def test_parse_date_accepts_iso_date_and_pandas_timestamp():
    assert parse_date("2026-12-04").isoformat() == "2026-12-04"
    assert parse_date(pd.Timestamp("2026-12-04")).isoformat() == "2026-12-04"


@pytest.mark.parametrize("value", [None, "", "04/12/2026", "2026-02-30", "nat"])
def test_parse_date_rejects_invalid_values(value):
    with pytest.raises(DateError):
        parse_date(value)


def test_working_days_between_q06_and_options():
    assert working_days_between("2026-12-04", "2026-12-14") == 5
    assert working_days_between("2026-12-04", "2026-12-14", include_start=True) == 6
    assert working_days_between("2026-12-04", "2026-12-14", include_end=True) == 6
    assert working_days_between("2026-12-04", "2026-12-14", include_start=True, include_end=True) == 7
    assert working_days_between("2026-12-05", "2026-12-06") == 0
    with pytest.raises(DateError):
        working_days_between("2026-12-14", "2026-12-04")


# --- Découverte, lecture, agrégation et provenance -------------------------

def test_describe_sources(tool):
    report = tool.describe_sources()
    assert report["tool"] == "describe_sources"
    assert report["facts"]["count"] == 3
    rows = {row["table"]: row for row in report["rows"]}
    assert set(rows) == {"employees", "projects", "tasks"}
    assert rows["employees"]["filename"] == "employees.xlsx"
    assert rows["employees"]["sheet"] == "Employees"
    assert rows["employees"]["row_count"] == 20
    assert rows["projects"]["row_count"] == 8
    assert rows["tasks"]["row_count"] == 40
    for name in rows:
        assert rows[name]["as_of"] == "2026-12-04"
    assert "Leave Remaining" in rows["employees"]["columns"]
    assert "Project Manager Name" in rows["projects"]["columns"]
    assert "Source Reference" in rows["tasks"]["columns"]


def test_lookup_exact_case_insensitive_and_provenance(tool):
    result = tool.lookup("projects", {"project name": "cloud backup migration"})
    assert result["tool"] == "lookup"
    assert result["facts"]["count"] == 1
    assert result["facts"]["matching_rows"] == 1
    assert result["facts"]["truncated"] is False
    assert result["rows"][0]["Project Manager Name"] == "Clara Nguyen"
    assert result["sources"] == [{
        "filename": "projects.xlsx", "sheet": "Projects", "row": 2,
        "citation": "projects.xlsx, feuille Projects, ligne 2",
    }]


def test_lookup_limit_and_truncation(tool):
    result = tool.lookup("employees", {"Department": "IT"}, limit=1)
    assert len(result["rows"]) == 1
    assert result["facts"]["count"] == 1
    assert result["facts"]["matching_rows"] > 1
    assert result["facts"]["truncated"] is True
    assert len(result["sources"]) == 1


def test_lookup_accepts_date_filter(tool):
    result = tool.lookup("tasks", {"Due Date": "2026-11-27"})
    ids = [row["Task ID"] for row in result["rows"]]
    assert "TSK-014" in ids and len(ids) == result["facts"]["matching_rows"]
    assert all(row["Due Date"] == "2026-11-27" for row in result["rows"])


def test_aggregate_sum_and_extreme_rows(tool):
    total = tool.aggregate("projects", "Actual Cost EUR", "sum")
    assert total["facts"]["value"] == 561500
    assert total["facts"]["matching_rows"] == 8
    assert total["facts"]["used_rows"] == 8
    assert len(total["sources"]) == 8
    assert all(source["filename"] == "projects.xlsx" for source in total["sources"])

    top = tool.aggregate("projects", "Actual Cost EUR", "max")
    assert top["facts"]["value"] == 251000
    assert [row["Project Name"] for row in top["facts"]["extreme_rows"]] == ["Client Portal Renewal"]

    count = tool.aggregate("employees", "Full Name", "count")
    assert count["facts"]["value"] == 20

    done_hours = tool.aggregate("tasks", "Estimated Hours", "sum", {"Status": "Done"})
    assert done_hours["facts"]["matching_rows"] == 22
    assert done_hours["facts"]["value"] > 0


def test_employee_leave_and_reconciliation(tool):
    result = tool.employee_leave("Ravi Patel")
    assert result["facts"] == {
        "employee_id": "ATS-011", "employee_name": "Ravi Patel", "as_of": "2026-12-04",
        "entitlement_days": 24, "carried_over_days": 4, "taken_days": 13,
        "remaining_days": 15, "calculated_remaining_days": 15, "reconciles": True,
    }
    assert result["sources"][0]["citation"] == "employees.xlsx, feuille Employees, ligne 12"
    assert tool.employee_leave("ATS-011")["facts"]["remaining_days"] == 15


def test_leave_request_facts(tool):
    result = tool.leave_request_facts("Ravi Patel", "2026-12-04", "2026-12-14", 5)
    facts = result["facts"]
    assert facts["remaining_days"] == 15
    assert facts["requested_days"] == 5
    assert facts["remaining_after_request_days"] == 10
    assert facts["has_enough_balance"] is True
    assert facts["working_days"] == 5
    assert "jours fériés" in facts["working_days_basis"]
    assert any("préavis" in note for note in result["notes"])

    too_long = tool.leave_request_facts("Ravi Patel", "2026-12-04", "2026-12-14", 20)["facts"]
    assert too_long["remaining_after_request_days"] == -5
    assert too_long["has_enough_balance"] is False


def test_project_details_and_overview(tool):
    details = tool.project_details("Client Portal Renewal")
    assert details["facts"]["project_id"] == "PRJ-2026-006"
    assert details["facts"]["baseline_duration_days"] == 361
    assert details["facts"]["schedule_slip_days"] == 42
    assert details["facts"]["schedule_variance_pct"] == 11.634
    assert details["facts"]["budget_variance_amount_eur"] == 22000
    assert details["facts"]["budget_variance_pct"] == 6.875
    assert details["sources"][0] == {
        "filename": "projects.xlsx", "sheet": "Projects", "row": 3,
        "citation": "projects.xlsx, feuille Projects, ligne 3",
    }
    assert tool.project_details("PRJ-2026-006")["facts"] == details["facts"]

    overview = tool.projects_overview()
    assert overview["facts"]["count"] == 8
    assert overview["facts"]["red_projects"] == ["Client Portal Renewal"]
    assert len(overview["sources"]) == 8
    assert all("schedule_variance_pct" in row for row in overview["rows"])


def test_tasks_report_defaults_and_as_of_rule(tool):
    result = tool.tasks_report()
    assert result["facts"]["as_of"] == "2026-12-04"
    assert result["facts"]["matching_tasks"] == 40
    assert [task["task_id"] for task in result["facts"]["overdue"]] == ["TSK-014"]
    assert [task["task_id"] for task in result["facts"]["completed_late"]] == [
        "TSK-003", "TSK-004", "TSK-020", "TSK-025"]
    rows = {row["Task ID"]: row for row in result["rows"]}
    assert rows["TSK-014"]["computed_overdue"] is True
    assert rows["TSK-036"]["computed_overdue"] is False


def test_tasks_report_due_on_as_of_is_not_overdue(tool):
    project = "Security Hardening after INC-2026-0412"
    on_due_date = tool.tasks_report(as_of="2026-12-09", project=project)
    assert on_due_date["facts"]["overdue"] == []
    next_day = tool.tasks_report(as_of="2026-12-10", project=project)
    assert [task["task_id"] for task in next_day["facts"]["overdue"]] == ["TSK-036"]


def test_tasks_report_reference_and_status_filters(tool):
    phishing = tool.tasks_report(source_reference="INC-2026-0412")
    assert phishing["facts"]["matching_tasks"] == 7
    assert [(task["task_id"], task["status"]) for task in phishing["facts"]["not_done"]] == [
        ("TSK-036", "In Progress"), ("TSK-037", "In Progress"),
        ("TSK-038", "Not Started"), ("TSK-040", "Not Started")]
    assert tool.tasks_report(source_reference="IA-")["facts"]["matching_tasks"] == 7
    assert tool.tasks_report(source_reference="IA-03")["facts"]["matching_tasks"] == 1
    done = tool.tasks_report(source_reference="IA-", status="Done")
    assert done["facts"]["matching_tasks"] == 3
    assert {row["Source Reference"] for row in done["rows"]} == {"IA-01", "IA-02", "IA-06"}
    a_actions = tool.tasks_report(source_reference="A-")
    assert {row["Source Reference"] for row in a_actions["rows"]}.isdisjoint(
        {"IA-01", "IA-02", "IA-03", "IA-04", "IA-05", "IA-06", "IA-07"})


# --- Origine PostgreSQL, erreurs, ambiguïté, lecture seule -----------------

def test_from_document_rows_propagates_document_id(tmp_path):
    originals = tmp_path / "originals"
    originals.mkdir()
    shutil.copyfile(TABLES / "employees.xlsx", originals / "employees.xlsx")
    rows = [{
        "file_type": "XLSX", "original_filename": "employees.xlsx",
        "storage_path": "originals/employees.xlsx", "document_id": "doc-emp",
        "title": "employees",
    }]
    indexed_tool = StructuredDataTool.from_document_rows(rows, storage_dir=tmp_path)
    source = indexed_tool.employee_leave("Ravi Patel")["sources"][0]
    assert source["document_id"] == "doc-emp"
    assert source["title"] == "employees"
    assert source["filename"] == "employees.xlsx"
    assert source["sheet"] == "Employees"
    assert source["row"] == 12
    assert source["citation"] == "employees.xlsx, feuille Employees, ligne 12"


def test_ambiguous_employee_is_rejected(tmp_path):
    employees = pd.read_excel(TABLES / "employees.xlsx", sheet_name="Employees")
    duplicate = employees[employees["Full Name"] == "Ravi Patel"].copy()
    duplicate["Employee ID"] = "ATS-999"
    with pd.ExcelWriter(tmp_path / "employees.xlsx") as writer:
        pd.concat([employees, duplicate], ignore_index=True).to_excel(
            writer, sheet_name="Employees", index=False)
        pd.DataFrame([["As-of date", "2026-12-04"]]).to_excel(
            writer, sheet_name="Notes", index=False, header=False)
    ambiguous_tool = StructuredDataTool.from_directory(tmp_path)
    with pytest.raises(ToolInputError, match="ambigu"):
        ambiguous_tool.employee_leave("Ravi Patel")


@pytest.mark.parametrize("call", [
    lambda t: t.lookup("unknown"),
    lambda t: t.lookup("employees", {"Unknown Column": "x"}),
    lambda t: t.lookup("employees", {"Full Name": "Nobody Here"}),
    lambda t: t.lookup("employees", limit=0),
    lambda t: t.lookup("employees", limit=101),
    lambda t: t.lookup("employees", {"Full Name": ["Ravi Patel"]}),
    lambda t: t.aggregate("projects", "Actual Cost EUR", "median"),
    lambda t: t.aggregate("employees", "Full Name", "sum"),
    lambda t: t.aggregate("projects", "Actual Cost EUR", "sum", {"Unknown": "x"}),
    lambda t: t.employee_leave("Nobody Here"),
    lambda t: t.leave_request_facts("Ravi Patel", "2026-13-01", "2026-12-14", 5),
    lambda t: t.leave_request_facts("Ravi Patel", "2026-12-14", "2026-12-04", 5),
    lambda t: t.leave_request_facts("Ravi Patel", "2026-12-04", "2026-12-14", 0),
    lambda t: t.project_details("Unknown Project"),
    lambda t: t.tasks_report(project="Unknown Project"),
    lambda t: t.tasks_report(source_reference="ZZZ-999"),
    lambda t: t.tasks_report(status="Unknown Status"),
    lambda t: t.tasks_report(as_of="2026-02-30"),
])
def test_invalid_operations_raise_tool_input_error(tool, call):
    with pytest.raises(ToolInputError):
        call(tool)


def test_from_directory_and_document_rows_reject_empty_inputs(tmp_path):
    with pytest.raises(ToolInputError):
        StructuredDataTool.from_directory(tmp_path)
    with pytest.raises(ToolInputError):
        StructuredDataTool.from_document_rows([], storage_dir=tmp_path)
    with pytest.raises(ToolInputError):
        StructuredDataTool.from_document_rows([{
            "file_type": "PDF", "original_filename": "doc.pdf",
            "storage_path": "originals/doc.pdf", "document_id": "x",
        }], storage_dir=tmp_path)


def test_workbooks_are_read_only(tool):
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(TABLES.glob("*.xlsx"))}
    names_before = set(before)
    tool.lookup("projects", {"Project ID": "PRJ-2026-006"})
    tool.aggregate("projects", "Actual Cost EUR", "sum")
    tool.employee_leave("Ravi Patel")
    tool.leave_request_facts("Ravi Patel", "2026-12-04", "2026-12-14", 5)
    tool.tasks_report()
    after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(TABLES.glob("*.xlsx"))}
    assert after == before
    assert set(after) == names_before


# --- Évaluation déterministe -------------------------------------------------

def test_evaluation_checks_pass(tool):
    questions = {question["id"]: question for question in load_questions("all")}
    checks = evaluate_checks(tool, questions)
    assert len(checks) == 10
    assert all(check["passed"] for check in checks), [c for c in checks if not c["passed"]]


def test_evaluation_script_writes_new_report_without_overwriting(tmp_path):
    report_path = tmp_path / "structured_tools.json"
    assert eval_main(["--out", str(report_path)]) == 0
    first_bytes = report_path.read_bytes()
    report = json.loads(first_bytes.decode("utf-8"))
    assert report["summary"] == {"checks_total": 10, "passed": 10, "failed": 0, "ok": True}
    assert report["meta"]["llm_used"] is False
    assert report["meta"]["read_only"] is True
    assert set(report["meta"]["datasets_sha256"]) == {"base", "extra"}
    assert set(report["meta"]["sources_sha256"]) == {"employees.xlsx", "projects.xlsx", "tasks.xlsx"}

    assert eval_main(["--out", str(report_path)]) == 1
    assert report_path.read_bytes() == first_bytes
