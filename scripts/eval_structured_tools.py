"""Évalue l'outil de données structurées Excel (Phase 3) sans modèle de langage.

Usage : python -m scripts.eval_structured_tools [--out chemin.json]

Le script lit les classeurs réels en lecture seule, vérifie des faits calculables
(questions Q06, Q09, Q11, Q12, Q13, X24, X25, X26) et écrit un nouveau rapport JSON
horodaté dans data/evaluation/results/. Aucun fichier de résultat existant n'est écrasé.
Code de sortie 0 si toutes les vérifications passent, 1 sinon.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from scripts.questions import FILES, load_questions
from src.config import BASE_DIR
from src.tools import StructuredDataTool

RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"
SOURCES_DIR = BASE_DIR / "data" / "structured_data"
EVALUATED_IDS = ("Q06", "Q09", "Q11", "Q12", "Q13", "X24", "X25", "X26")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True)
        return completed.stdout.strip() or None
    except Exception:
        return None


def _pick(mapping: dict, keys: tuple[str, ...]) -> dict:
    return {key: mapping[key] for key in keys}


def evaluate_checks(tool: StructuredDataTool, questions: dict[str, dict]) -> list[dict]:
    """Exécute les vérifications déterministes et renvoie le détail de chacune."""
    checks: list[dict] = []

    def add(question_id: str, description: str, expected, function, accept=None) -> None:
        question = questions[question_id]
        try:
            observed = function(tool)
            passed = observed == expected if accept is None else bool(accept(observed))
        except Exception as exc:  # le rapport doit garder une trace même si l'outil échoue
            observed = {"error": f"{type(exc).__name__}: {exc}"}
            passed = False
        checks.append({
            "id": question_id,
            "category": question["category"],
            "question": question["question"],
            "expected_answer": question["expected_answer"],
            "description": description,
            "expected": expected,
            "observed": observed,
            "passed": passed,
        })

    leave_keys = ("remaining_days", "remaining_after_request_days", "has_enough_balance", "working_days")
    expected_leave = {"remaining_days": 15, "remaining_after_request_days": 10,
                      "has_enough_balance": True, "working_days": 5}
    add("Q06", "Solde de Ravi Patel et jours ouvrés entre le 4 et le 14 décembre 2026",
        expected_leave,
        lambda t: _pick(t.leave_request_facts("Ravi Patel", "2026-12-04", "2026-12-14", 5)["facts"], leave_keys))

    project_keys = ("baseline_end", "forecast_end", "schedule_slip_days",
                    "schedule_variance_pct", "budget_variance_pct")
    expected_project = {"baseline_end": "2027-02-26", "forecast_end": "2027-04-09",
                        "schedule_slip_days": 42, "schedule_variance_pct": 11.634,
                        "budget_variance_pct": 6.875}
    add("Q09", "Client Portal Renewal : retard de planning et écart de budget recalculés",
        expected_project,
        lambda t: _pick(t.project_details("Client Portal Renewal")["facts"], project_keys))

    def corrective_actions(tool: StructuredDataTool) -> dict:
        facts = tool.tasks_report(source_reference="INC-2026-0412")["facts"]
        return {
            "matching_tasks": facts["matching_tasks"],
            "not_done": [(item["task_id"], item["status"]) for item in facts["not_done"]],
            "by_status": facts["by_status"],
        }

    expected_actions = {
        "matching_tasks": 7,
        "not_done": [("TSK-036", "In Progress"), ("TSK-037", "In Progress"),
                     ("TSK-038", "Not Started"), ("TSK-040", "Not Started")],
        "by_status": {"Done": 3, "In Progress": 2, "Not Started": 2},
    }
    add("Q11", "Actions correctives de l'incident de phishing non terminées au 4 décembre 2026",
        expected_actions, corrective_actions)

    def total_actual_cost(tool: StructuredDataTool) -> dict:
        facts = tool.aggregate("projects", "Actual Cost EUR", "sum")["facts"]
        return _pick(facts, ("value", "matching_rows", "used_rows"))

    add("Q12", "Total des coûts réels des projets", {"value": 561500, "matching_rows": 8, "used_rows": 8},
        total_actual_cost)

    def top_spender(tool: StructuredDataTool) -> dict:
        facts = tool.aggregate("projects", "Actual Cost EUR", "max")["facts"]
        return {"value": facts["value"],
                "projects": [row["Project Name"] for row in facts["extreme_rows"]]}

    add("Q12", "Projet ayant dépensé le plus (coût réel maximal)", {
        "value": 251000,
        "projects": ["Client Portal Renewal"],
    }, top_spender)

    def task_ids(tool: StructuredDataTool, key: str) -> list[str]:
        return [item["task_id"] for item in tool.tasks_report()["facts"][key]]

    add("Q13", "Tâches en retard au 4 décembre 2026", ["TSK-014"],
        lambda t: task_ids(t, "overdue"))
    add("Q13", "Tâches terminées en retard", ["TSK-003", "TSK-004", "TSK-020", "TSK-025"],
        lambda t: task_ids(t, "completed_late"))

    add("X24", "Manager du projet Cloud Backup Migration",
        "Clara Nguyen",
        lambda t: t.lookup("projects", {"Project Name": "Cloud Backup Migration"})["rows"][0]["Project Manager Name"])

    leave_x25_keys = ("entitlement_days", "carried_over_days", "taken_days",
                      "remaining_days", "reconciles")
    expected_x25 = {"entitlement_days": 26, "carried_over_days": 2, "taken_days": 17,
                    "remaining_days": 11, "reconciles": True}
    add("X25", "Solde de congés restant de Marc Oduya", expected_x25,
        lambda t: _pick(t.employee_leave("Marc Oduya")["facts"], leave_x25_keys))

    add("X26", "Manager de Leila Haddad", "Nadia Verlaine",
        lambda t: t.lookup("employees", {"Full Name": "Leila Haddad"})["rows"][0]["Manager Name"])

    return checks


def _default_output_path() -> Path:
    base = RESULTS_DIR / f"structured_tools_phase3_{time.strftime('%Y%m%d-%H%M%S')}.json"
    if not base.exists():
        return base
    index = 2
    while True:
        candidate = base.with_name(f"{base.stem}_{index}{base.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def _metadata() -> dict:
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase": "phase3_structured_tools",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "llm_used": False,
        "read_only": True,
        "config": {
            "tool": "StructuredDataTool.from_directory",
            "sources_directory": "data/structured_data",
            "evaluated_ids": list(EVALUATED_IDS),
        },
        "datasets_sha256": {name: _sha256_file(path) for name, path in FILES.items()},
        "sources_sha256": {
            path.name: _sha256_file(path) for path in sorted(SOURCES_DIR.glob("*.xlsx"))
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="chemin du rapport JSON (ne doit pas déjà exister)")
    args = parser.parse_args(argv)

    if args.out is not None and args.out.exists():
        print(f"Le fichier de résultat existe déjà : {args.out} (aucun écrasement).")
        return 1

    questions = {question["id"]: question for question in load_questions("all")}
    try:
        tool = StructuredDataTool.from_directory(SOURCES_DIR)
        checks = evaluate_checks(tool, questions)
    except Exception as exc:
        print(f"Évaluation impossible : {type(exc).__name__}: {exc}")
        return 1

    passed = sum(check["passed"] for check in checks)
    output = {
        "meta": _metadata(),
        "summary": {
            "checks_total": len(checks),
            "passed": passed,
            "failed": len(checks) - passed,
            "ok": passed == len(checks),
        },
        "checks": checks,
        "evaluated_questions": {question_id: questions[question_id] for question_id in EVALUATED_IDS},
    }
    out_path = args.out or _default_output_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Outil structuré Excel (Phase 3) : {passed}/{len(checks)} vérifications réussies")
    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}  {check['id']}  {check['description']}")
        if not check["passed"]:
            print(f"      attendu : {check['expected']}")
            print(f"      observé : {check['observed']}")
    try:
        shown = out_path.relative_to(BASE_DIR)
    except ValueError:
        shown = out_path
    print(f"Rapport enregistré : {shown}")
    return 0 if output["summary"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
