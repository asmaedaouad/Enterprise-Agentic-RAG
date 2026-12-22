"""Audit déterministe Phase 5B : citations, nombres, entités et nettoyage du contexte Excel.

Aucun LLM, aucun Ollama, aucun PostgreSQL : l'audit utilise un faux modèle et des contextes
construits. Il écrit un rapport horodaté dans data/evaluation/results/ et n'écrase jamais un
fichier `--out` déjà présent.

    python -m scripts.eval_grounding
    python -m scripts.eval_grounding --out data/evaluation/results/mon_audit.json
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.agent.orchestrator import _clean_payload, _render_tool_context
from src.agent.planner import ToolCall
from src.generation.generator import generate_answer
from src.generation.llm import LLMReply
from src.generation.prompt import AGENT_SYSTEM_PROMPT
from src.generation.verification import extract_entities, extract_numbers, verify_grounding

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True)
        return completed.stdout.strip() or None
    except Exception:
        return None


class _FakeLLM:
    model_name, num_ctx = "audit-faux-llm", 4096

    def __init__(self, text: str):
        self.text = text

    def chat(self, messages):
        return LLMReply(text=self.text, seconds=0.01, prompt_tokens=10, output_tokens=5)


_PASSAGE = {
    "text": "Full-time employees receive 24 working days of paid annual leave per year. "
            "After 5 years of service they receive one extra day. "
            "The Client Portal Renewal forecast cost is 6.875% over budget.",
    "citation": "Employee Handbook, p. 3, Annual leave",
    "document_id": "handbook", "title": "Employee Handbook", "section": "Annual leave",
    "page_start": 3, "page_end": 3, "source_type": "pdf", "score": 0.9,
}
_TOOL_CONTEXT = {
    "tool": "aggregate", "citation": "projects.xlsx, feuille Projects, lignes 2-9",
    "document_id": "projects-doc", "title": "projects", "section": "Projects",
    "source_type": "xlsx_tool", "truncated": False,
    "text": '{"tool": "aggregate", "facts": {"value": 561500, "extreme_rows": '
            '[{"Project Name": "Client Portal Renewal", "Actual Cost EUR": 251000}]}}',
}


def _record(checks: list[dict], check_id: str, description: str, passed: bool,
            details: dict[str, Any] | None = None) -> None:
    checks.append({"id": check_id, "description": description, "passed": bool(passed),
                   "details": details or {}})


def _run_checks() -> list[dict]:
    checks: list[dict] = []

    numbers = extract_numbers("Total EUR 561,500 [1], also 561 500 and 11,6 %, at 09:05.")
    _record(checks, "numbers_normalized",
            "Les écritures 561,500 / 561 500 / 561500 sont équivalentes et les citations ignorées",
            numbers == ["561500", "11.6", "9:5"], {"numbers": numbers})

    warnings, details = verify_grounding(
        "Employees receive 24 working days and one extra day after 5 years [1].", [_PASSAGE], [], [1])
    _record(checks, "grounded_answer_clean",
            "Une réponse entièrement soutenue par le contexte cité ne produit aucun avertissement",
            warnings == [] and details["checked"] is True, {"warnings": warnings})

    warnings, details = verify_grounding(
        "Employees receive 30 working days of leave [1].", [_PASSAGE], [], [1])
    _record(checks, "invented_number_detected",
            "Un nombre absent du contexte cité produit unsupported_number",
            warnings == ["unsupported_number"] and details["unsupported_numbers"] == ["30"],
            {"warnings": warnings, "unsupported_numbers": details["unsupported_numbers"]})

    warnings, details = verify_grounding(
        "The variance is 6.9% over budget [1].", [_PASSAGE], [], [1])
    _record(checks, "rounded_number_accepted",
            "Un arrondi décimal du contexte (6.9 pour 6.875) est accepté",
            warnings == [] and details["unsupported_numbers"] == [],
            {"warnings": warnings})

    warnings, details = verify_grounding(
        "Ravi Patel approved Client Portal Renewal [1].", [_PASSAGE], [], [1])
    _record(checks, "invented_entity_detected",
            "Un nom propre absent du contexte cité produit unsupported_entity",
            warnings == ["unsupported_entity"] and "Ravi Patel" in details["unsupported_entities"],
            {"warnings": warnings, "unsupported_entities": details["unsupported_entities"]})

    tags = extract_entities("Overdue: TSK-014. IA-03 is In Progress. Ravi Patel met Nadia Verlaine.")
    _record(checks, "entities_identifiers_detected",
            "Les identifiants (TSK-014, IA-03) et les noms propres sont extraits",
            {"TSK-014", "IA-03", "Ravi Patel", "Nadia Verlaine"} <= set(tags), {"entities": tags})

    llm = _FakeLLM("Total information: EUR 561,500 [1] and 999 days [2].")
    result = generate_answer("question", [_PASSAGE], tool_contexts=[_TOOL_CONTEXT], llm=llm)
    _record(checks, "mixed_context_number_check",
            "Réponse mixte (passage + outil) : les nombres sont vérifiés contre les contextes cités",
            "unsupported_number" in result["warnings"]
            and result["verification"]["unsupported_numbers"] == ["999"],
            {"warnings": result["warnings"],
             "unsupported_numbers": result["verification"]["unsupported_numbers"]})

    material_rounds = []
    for text in ("Answer [9].", "Answer without any citation.", "NOT_FOUND"):
        material_rounds.append(generate_answer("question", [_PASSAGE], llm=_FakeLLM(text)))
    _record(checks, "verification_skips_uncertain_cases",
            "Réponse refusée, non citée ou à citation invalide : la vérification ne conclut pas",
            all(r["verification"]["checked"] is False for r in material_rounds)
            and all("unsupported_number" not in r["warnings"] for r in material_rounds),
            {"reasons": [r["verification"]["reason"] for r in material_rounds]})

    truncated = {**_TOOL_CONTEXT, "truncated": True}
    result = generate_answer("question", [], tool_contexts=[truncated], llm=_FakeLLM("It is 99 days [1]."))
    _record(checks, "truncated_tool_context_skips_verification",
            "Un contexte d'outil tronqué désactive la vérification au lieu de produire une fausse alerte",
            result["verification"] == {"checked": False, "reason": "truncated_context", "cited": [],
                                       "numbers_checked": [], "unsupported_numbers": [],
                                       "entities_checked": [], "unsupported_entities": []},
            {"verification": result["verification"]})

    call = ToolCall(tool="aggregate", arguments={"table": "projects", "column": "Actual Cost EUR"})
    result = {"tool": "aggregate",
              "facts": {"value": 561500, "empty": None, "duplicates": ["a", "a"],
                        "extreme_rows": [{"Project Name": "Client Portal Renewal"}]},
              "rows": [{"_secret": "x", "Project Name": "Client Portal Renewal"}],
              "sources": [{"filename": "projects.xlsx", "sheet": "Projects", "row": 2}]}
    context, truncated = _render_tool_context(call, result)
    _record(checks, "tool_context_cleaned",
            "Contexte Excel nettoyé : clés privées, vides et doublons retirés, lignes internes exclues",
            "empty" not in context["text"] and "_secret" not in context["text"]
            and context["text"].count('"a"') == 1 and '"value": 561500' in context["text"]
            and truncated is False,
            {"context_text": context["text"]})

    cleaned = _clean_payload({"a": "  x   y  ", "_private": 1, "none": None, "list": []})
    _record(checks, "payload_cleanup_primitive",
            "Chaînes normalisées, clés privées et valeurs vides retirées",
            cleaned == {"a": "x y"}, {"cleaned": cleaned})

    _record(checks, "prompt_forbids_row_numbers_as_citations",
            "Le prompt de l'agent interdit explicitement d'utiliser les numéros de ligne comme citations",
            "Never use row numbers" in AGENT_SYSTEM_PROMPT, {})

    return checks


def main_cli(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="chemin du rapport JSON (ne doit pas déjà exister)")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        print(f"Le fichier de résultat existe déjà : {args.out} (aucun écrasement).")
        return 1

    checks = _run_checks()
    passed = sum(check["passed"] for check in checks)
    output = {
        "meta": {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "phase": "phase5b_grounding_verification",
            "git_commit": _git("rev-parse", "HEAD"),
            "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "python": platform.python_version(),
            "llm_used": False,
            "config": {"mode": "deterministic_offline_audit",
                       "dataset": "crafted passages and tool contexts"},
        },
        "summary": {"checks_total": len(checks), "passed": passed,
                    "failed": len(checks) - passed, "ok": passed == len(checks)},
        "checks": checks,
    }
    out_path = args.out or (RESULTS_DIR / f"grounding_phase5b_{time.strftime('%Y%m%d-%H%M%S')}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audit grounding Phase 5B : {passed}/{len(checks)} vérifications réussies")
    for check in checks:
        if not check["passed"]:
            print(f"FAIL  {check['id']}  {check['description']}  {check['details']}")
    try:
        shown = out_path.relative_to(BASE_DIR)
    except ValueError:
        shown = out_path
    print(f"Rapport enregistré : {shown}")
    return 0 if output["summary"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main_cli())
