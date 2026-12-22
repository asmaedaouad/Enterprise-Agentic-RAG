"""Évalue l'agent de la Phase 4 : plan déterministe puis génération complète.

Deux modes :
  python -m scripts.eval_agent --plan-only
      Vérifie, sans LLM ni PostgreSQL, que chaque question du jeu choisi produit le bon plan
      (outil Excel + retrieval, outil seul, ou retrieval seul). Écrit agent_plans_phase4_<date>.json.

  python -m scripts.eval_agent --set base --k 8 --mode hybrid
      Pose les questions au système complet (agent + outil Excel + retrieval + modèle Ollama)
      dans les mêmes conditions que la baseline et enregistre un nouveau rapport horodaté.
      Nécessite PostgreSQL et Ollama lancés, documents indexés et classeurs Excel en base.

Aucun fichier de résultat existant n'est écrasé.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from scripts.eval_generation import evaluate, print_report
from scripts.questions import FILES, SETS, load_questions
from src.agent import answer_with_agent, plan_question
from src.config import BASE_DIR
from src.tools import StructuredDataTool

RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"
SOURCES_DIR = BASE_DIR / "data" / "structured_data"

# Attendu sur les jeux d'évaluation actuels : (retrieval nécessaire, outils attendus).
EXPECTED_STRUCTURED_PLANS: dict[str, tuple[bool, list[str]]] = {
    "Q06": (True, ["leave_request_facts"]),
    "Q09": (True, ["project_details"]),
    "Q10": (True, ["tasks_report"]),
    "Q11": (False, ["tasks_report"]),
    "Q12": (False, ["aggregate", "aggregate"]),
    "Q13": (False, ["tasks_report"]),
    "X24": (False, ["lookup"]),
    "X25": (False, ["employee_leave"]),
    "X26": (False, ["lookup"]),
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True)
        return completed.stdout.strip() or None
    except Exception:
        return None


def _unique_timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _default_output_path(prefix: str) -> Path:
    base = RESULTS_DIR / f"{prefix}_{_unique_timestamp()}.json"
    if not base.exists():
        return base
    index = 2
    while True:
        candidate = base.with_name(f"{base.stem}_{index}{base.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def _metadata(phase: str, config: dict[str, Any], llm_used: bool) -> dict[str, Any]:
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase": phase,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": platform.python_version(),
        "llm_used": llm_used,
        "config": config,
        "datasets_sha256": {name: _sha256_file(path) for name, path in FILES.items()},
        "sources_sha256": {path.name: _sha256_file(path) for path in sorted(SOURCES_DIR.glob("*.xlsx"))},
    }


def plan_audit(questions: list[dict], tool: StructuredDataTool) -> list[dict]:
    """Vérifie le plan de chaque question contre les attentes du jeu d'évaluation."""
    checks: list[dict] = []
    for question in questions:
        expected_retrieval, expected_tools = EXPECTED_STRUCTURED_PLANS.get(question["id"], (True, []))
        plan = plan_question(question["question"], tool)
        observed_tools = [call.tool for call in plan.tool_calls]
        passed = plan.use_retrieval is expected_retrieval and observed_tools == expected_tools
        checks.append({
            "id": question["id"],
            "question": question["question"],
            "expected_use_retrieval": expected_retrieval,
            "expected_tools": expected_tools,
            "observed_use_retrieval": plan.use_retrieval,
            "observed_tools": observed_tools,
            "observed_plan": plan.as_dict(),
            "passed": passed,
        })
    return checks


def _write_report(path: Path, output: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_plan_audit(args: argparse.Namespace) -> int:
    questions = load_questions(args.set)
    if args.ids:
        wanted = {item.strip().upper() for item in args.ids.split(",")}
        questions = [question for question in questions if question["id"] in wanted]
        if not questions:
            sys.exit(f"Aucune question ne correspond à : {args.ids}")
    try:
        tool = StructuredDataTool.from_directory(SOURCES_DIR)
    except Exception as exc:
        print(f"Audit des plans impossible : {type(exc).__name__}: {exc}")
        return 1
    checks = plan_audit(questions, tool)
    passed = sum(check["passed"] for check in checks)
    structured = sum(bool(check["expected_tools"]) for check in checks)
    output = {
        "meta": _metadata("phase4_agent_plans", {
            "mode": "plan_only",
            "set": args.set,
            "questions": len(questions),
            "tool": "StructuredDataTool.from_directory",
            "sources_directory": "data/structured_data",
        }, llm_used=False),
        "summary": {
            "checks_total": len(checks), "passed": passed, "failed": len(checks) - passed,
            "ok": passed == len(checks), "structured_questions": structured,
            "retrieval_only_questions": len(checks) - structured,
        },
        "checks": checks,
    }
    out_path = args.out or _default_output_path("agent_plans_phase4")
    _write_report(out_path, output)
    print(f"Plans de l'agent (Phase 4) : {passed}/{len(checks)} vérifications réussies "
          f"({structured} questions structurées, {len(checks) - structured} en retrieval seul)")
    for check in checks:
        if not check["passed"]:
            print(f"FAIL  {check['id']}  attendu retrieval={check['expected_use_retrieval']} "
                  f"outils={check['expected_tools']} ; observé retrieval={check['observed_use_retrieval']} "
                  f"outils={check['observed_tools']}")
    try:
        shown = out_path.relative_to(BASE_DIR)
    except ValueError:
        shown = out_path
    print(f"Rapport enregistré : {shown}")
    return 0 if output["summary"]["ok"] else 1


def _augment_agent_rows(rows: list[dict], extras: list[dict]) -> None:
    for row, extra in zip(rows, extras):
        row.update(extra)
        if row["answerable"]:
            expected = set(row["expected_files"])
            cited = set(row["cited_files"])
            row["cited_any"] = bool(expected & cited)
            row["cited_all"] = expected <= cited


def _run_full_eval(args: argparse.Namespace) -> int:
    from src.document_management import db
    from src.generation.llm import OllamaLLM, get_llm

    llm = OllamaLLM(model_name=args.model) if args.model else get_llm()
    rows = db.list_documents()
    doc_names = {row["document_id"]: row["original_filename"] for row in rows}
    if not doc_names:
        print("Aucun document en base : lance l'API et indexe les documents d'abord.")
        return 1
    try:
        tool = StructuredDataTool.from_document_rows(rows)
    except Exception as exc:
        print(f"Outil Excel indisponible depuis PostgreSQL : {type(exc).__name__}: {exc}")
        return 1

    questions = load_questions(args.set)
    if args.ids:
        wanted = {item.strip().upper() for item in args.ids.split(",")}
        questions = [question for question in questions if question["id"] in wanted]
        if not questions:
            print(f"Aucune question ne correspond à : {args.ids}")
            return 1

    extras: list[dict] = []

    def ask(question: str) -> dict:
        result = answer_with_agent(question, k=args.k, mode=args.mode, llm=llm, tool=tool)
        plan = result.get("plan") or {}
        extras.append({
            "planned_tools": [call["tool"] for call in plan.get("tool_calls", [])],
            "plan_use_retrieval": plan.get("use_retrieval"),
            "tools_used": result.get("tools_used", []),
            "tool_statuses": [item.get("status") for item in result.get("tool_results", [])],
        })
        return result

    print(f"{len(questions)} question(s). Sur CPU chaque réponse peut prendre 30 s à quelques minutes.")
    result = evaluate(questions, ask, doc_names)
    _augment_agent_rows(result["rows"], extras)
    rows_with_tools = [row for row in result["rows"] if row["planned_tools"]]
    result["summary"].update({
        "questions_with_tool_plan": len(rows_with_tools),
        "questions_with_tools_used": sum(bool(row["tools_used"]) for row in result["rows"]),
        "tool_plan_ids": [row["id"] for row in rows_with_tools],
        "tool_errors": sum(any(status in ("error", "unavailable") for status in row["tool_statuses"])
                           for row in result["rows"]),
        "tool_not_cited": sum("tool_not_cited" in row["warnings"] for row in result["rows"]),
        "tool_context_truncated": sum("tool_context_truncated" in row["warnings"] for row in result["rows"]),
    })
    meta = {
        "model": llm.model_name, "mode": args.mode, "k": args.k, "set": args.set,
        "agent": "deterministic_planner_plus_structured_tool",
        "tool": "StructuredDataTool.from_document_rows",
    }
    print_report(result, meta)
    out_path = args.out or _default_output_path(
        f"agent_generation_{args.set}_{llm.model_name.replace(':', '-')}_k{args.k}")
    output = {"meta": _metadata("phase4_agent_generation", meta, llm_used=True), **result}
    _write_report(out_path, output)
    try:
        shown = out_path.relative_to(BASE_DIR)
    except ValueError:
        shown = out_path
    print(f"\nRésultats complets : {shown}")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-only", action="store_true", help="audit déterministe des plans, sans LLM ni base")
    parser.add_argument("--set", choices=SETS, default="base", help="jeu de questions : base (20), extra (31) ou all (51)")
    parser.add_argument("--ids", help="seulement ces questions, ex. Q06,Q12 ou X24,X25")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--mode", choices=("dense", "hybrid"), default="hybrid")
    parser.add_argument("--model", help="modèle Ollama (défaut : OLLAMA_LLM_MODEL, soit mistral:7b)")
    parser.add_argument("--out", type=Path, help="chemin du rapport JSON (ne doit pas déjà exister)")
    args = parser.parse_args(argv)

    if args.out is not None and args.out.exists():
        print(f"Le fichier de résultat existe déjà : {args.out} (aucun écrasement).")
        return 1
    if args.plan_only:
        return _run_plan_audit(args)
    return _run_full_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
