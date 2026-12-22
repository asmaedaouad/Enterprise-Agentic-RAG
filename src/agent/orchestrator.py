"""Exécute le plan de l'agent : outil Excel déterministe et/ou retrieval, puis génération citée.

Aucun LLM dans la planification : le plan vient de `planner.plan_question`. Le modèle de
langage ne sert qu'à rédiger la réponse finale à partir de faits vérifiés et de passages
numérotés. Si l'outil structuré est indisponible ou échoue, l'agent retombe sur le retrieval
(avec un avertissement) au lieu de faire échouer la question.
"""
import json
from collections.abc import Callable, Iterable
from typing import Any

from src.agent.planner import AgentPlan, ToolCall, plan_question
from src.generation.generator import generate_answer
from src.generation.llm import LLM
from src.retrieval.query import validate_question
from src.retrieval.retriever import DEFAULT_K, DEFAULT_MODE, retrieve
from src.tools import StructuredDataTool, ToolError

MAX_TOOL_CONTEXT_CHARS = 4000
_ROWS_IN_DEBUG = 5

# Catégorie de chaque classeur : le contrôle d'accès s'applique avant le chargement de l'outil.
TABLE_CATEGORIES: dict[str, str] = {"employees": "HR", "projects": "Projects", "tasks": "Projects"}
_ARG_TABLE = "__arg_table__"
_TOOL_TABLES: dict[str, tuple[str, ...]] = {
    "lookup": (_ARG_TABLE,),
    "aggregate": (_ARG_TABLE,),
    "employee_leave": ("employees",),
    "leave_request_facts": ("employees",),
    "project_details": ("projects",),
    "projects_overview": ("projects",),
    "tasks_report": ("tasks",),
    "describe_sources": ("employees", "projects", "tasks"),
}


def tool_call_categories(call: ToolCall) -> frozenset[str]:
    """Catégories des classeurs qu'un appel d'outil peut lire.

    Un outil inconnu reçoit une catégorie sentinelle : il est donc refusé pour tout
    utilisateur, avant même la tentative d'appel.
    """
    tables = _TOOL_TABLES.get(call.tool)
    if tables is None:
        return frozenset({"__unknown__"})
    if tables == (_ARG_TABLE,):
        tables = (str(call.arguments.get("table") or "").casefold(),)
    return frozenset(TABLE_CATEGORIES[table] for table in tables if table in TABLE_CATEGORIES)


def rows_for_categories(rows: Iterable[dict], allowed_categories: Iterable[str] | None) -> list[dict]:
    """Lignes `documents` que l'utilisateur a le droit de lire (None = aucune restriction)."""
    rows = list(rows)
    if allowed_categories is None:
        return rows
    allowed = set(allowed_categories)
    return [row for row in rows if row.get("category") in allowed]


def _load_tool_from_db(allowed_categories: Iterable[str] | None = None) -> StructuredDataTool | None:
    """Charge les classeurs Excel autorisés depuis PostgreSQL (lecture seule)."""
    try:
        from src.document_management import db
        rows = rows_for_categories(db.list_documents(), allowed_categories)
        return StructuredDataTool.from_document_rows(rows)
    except Exception:
        return None


def _add_warning(warnings: list[str], code: str) -> None:
    if code not in warnings:
        warnings.append(code)


def _rows_label(rows: list[int]) -> str:
    rows = sorted(set(rows))
    if not rows:
        return ""
    if len(rows) == 1:
        return f"ligne {rows[0]}"
    ranges: list[str] = []
    start = previous = rows[0]
    for row in rows[1:]:
        if row == previous + 1:
            previous = row
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = row
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return "lignes " + ", ".join(ranges)


def format_source_citation(sources: list[dict[str, Any]]) -> str:
    """Regroupe les références de feuilles/lignes d'un résultat d'outil en une citation lisible."""
    groups: dict[tuple[str, str], list[int]] = {}
    for source in sources:
        filename = str(source.get("filename") or "classeur Excel")
        sheet = str(source.get("sheet") or "")
        groups.setdefault((filename, sheet), [])
        try:
            groups[(filename, sheet)].append(int(source.get("row")))
        except (TypeError, ValueError):
            continue
    parts = []
    for (filename, sheet), rows in groups.items():
        label = _rows_label(rows)
        sheet_part = f"feuille {sheet}" if sheet else ""
        details = ", ".join(part for part in (sheet_part, label) if part)
        parts.append(f"{filename}, {details}" if details else filename)
    return " ; ".join(parts) or "outil Excel"


def _clean_payload(value: Any) -> Any:
    """Nettoie le contexte d'outil avant le prompt (Phase 5B).

    Retire les clés privées, les valeurs vides/nulles et les doublons de liste ; normalise
    les espaces des chaînes. Le modèle reçoit ainsi des faits utiles, sans bruit ni champs
    internes qui pourraient être recopiés comme des citations.
    """
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).startswith("_"):
                continue
            item = _clean_payload(item)
            if item is None or item == "" or item == [] or item == {}:
                continue
            cleaned[str(key)] = item
        return cleaned
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        seen: set[str] = set()
        for item in value:
            item = _clean_payload(item)
            if item is None or item == "" or item == [] or item == {}:
                continue
            marker = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
            if marker in seen:
                continue
            seen.add(marker)
            items.append(item)
        return items
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def _render_tool_context(call: ToolCall, result: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Transforme un résultat d'outil en bloc numéroté pour le prompt et en source citable."""
    facts = result.get("facts") or {}
    if call.context_keys is not None:
        facts = {key: facts[key] for key in call.context_keys if key in facts}
    payload: dict[str, Any] = {
        "tool": result.get("tool", call.tool),
        "arguments": call.arguments,
        "facts": facts,
    }
    # Pour lookup, les valeurs demandées (manager, etc.) sont dans les lignes, pas dans facts.
    if call.tool == "lookup":
        payload["rows"] = result.get("rows", [])
    if result.get("notes"):
        payload["notes"] = result["notes"]
    payload = _clean_payload(payload)
    text = json.dumps(payload, ensure_ascii=False)
    truncated = len(text) > MAX_TOOL_CONTEXT_CHARS
    if truncated:
        text = text[:MAX_TOOL_CONTEXT_CHARS].rstrip() + "…[tronqué]"

    sources = list(result.get("sources") or [])
    first = sources[0] if sources else {}
    sheet = first.get("sheet")
    context = {
        "tool": result.get("tool", call.tool),
        "arguments": dict(call.arguments),
        "citation": format_source_citation(sources),
        "document_id": first.get("document_id"),
        "title": first.get("title") or first.get("filename"),
        "section": sheet,
        "source_type": "xlsx_tool",
        "text": text,
        "sources": sources,
        "truncated": truncated,
    }
    return context, truncated


def _execute_tool_calls(tool: StructuredDataTool | None, plan: AgentPlan,
                        warnings: list[str],
                        allowed_categories: Iterable[str] | None = None,
                        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    contexts: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    tools_used: list[str] = []
    allowed = None if allowed_categories is None else set(allowed_categories)
    for call in plan.tool_calls:
        if allowed is not None:
            forbidden = sorted(tool_call_categories(call) - allowed)
            if forbidden:
                _add_warning(warnings, "tool_forbidden")
                tool_results.append({
                    "tool": call.tool, "arguments": dict(call.arguments), "status": "forbidden",
                    "error": f"Classeur non autorisé pour ce rôle : {', '.join(forbidden)}.",
                    "sources": [], "facts": {},
                })
                continue
        if tool is None:
            _add_warning(warnings, "tool_unavailable")
            tool_results.append({
                "tool": call.tool, "arguments": dict(call.arguments), "status": "unavailable",
                "error": "outil structuré Excel indisponible", "sources": [], "facts": {},
            })
            continue
        try:
            method = getattr(tool, call.tool)
            if not callable(method):
                raise ToolError(f"Outil inconnu : {call.tool!r}.")
            result = method(**call.arguments)
            context, truncated = _render_tool_context(call, result)
        except Exception as exc:
            _add_warning(warnings, "tool_error")
            tool_results.append({
                "tool": call.tool, "arguments": dict(call.arguments), "status": "error",
                "error": f"{type(exc).__name__}: {exc}", "sources": [], "facts": {},
            })
            continue
        if truncated:
            _add_warning(warnings, "tool_context_truncated")
        contexts.append(context)
        if call.tool not in tools_used:
            tools_used.append(call.tool)
        rows = list(result.get("rows") or [])
        tool_results.append({
            "tool": result.get("tool", call.tool),
            "arguments": dict(call.arguments),
            "status": "ok",
            "citation": context["citation"],
            "document_id": context["document_id"],
            "sources": list(result.get("sources") or []),
            "facts": result.get("facts") or {},
            "notes": list(result.get("notes") or []),
            "rows_returned": len(rows),
            "rows_preview": rows[:_ROWS_IN_DEBUG],
            "truncated": truncated,
            "context_chars": len(context["text"]),
        })
    return contexts, tool_results, tools_used


def build_contextual_question(question: str, conversation_history: list[dict] | None = None) -> str:
    """Question enrichie des questions précédentes de l'utilisateur, pour le plan et le retrieval.

    Seules les questions de l'utilisateur sont reprises ; les réponses précédentes de
    l'assistant ne servent jamais de source ni de requête de recherche.
    """
    if not conversation_history:
        return question
    previous = [" ".join(str(item.get("content") or "").split())[:300]
                for item in conversation_history if item.get("role") == "user"]
    previous = [text for text in previous[-3:] if text]
    if not previous:
        return question
    return " ".join([*previous, question])


def answer_with_agent(question: str, k: int = DEFAULT_K, mode: str = DEFAULT_MODE, category: str | None = None,
                      llm: LLM | None = None, store=None, embedder=None,
                      tool: StructuredDataTool | None = None,
                      tool_loader: Callable[[Iterable[str] | None], StructuredDataTool | None] | None = None,
                      allowed_categories: Iterable[str] | None = None,
                      conversation_history: list[dict] | None = None) -> dict:
    """Planifie puis répond : outil Excel déterministe, retrieval, ou les deux.

    `allowed_categories` est la liste blanche de l'utilisateur (ACL). None = aucune restriction
    (scripts d'évaluation internes) ; l'API transmet toujours les catégories du principal.
    Le filtre s'applique avant le chargement de l'outil, à chaque appel d'outil et au retrieval.

    - Si le plan ne contient aucun appel d'outil : comportement RAG inchangé (retrieval + génération).
    - Si l'outil échoue ou manque : avertissement (`tool_error` / `tool_unavailable`) et repli retrieval.
    - Si l'outil est interdit par l'ACL : avertissement `tool_forbidden` et repli retrieval.
    - Si le plan est uniquement outil et que l'outil réussit : aucun appel d'embedding/retrieval.
    """
    question = validate_question(question)
    contextual_question = build_contextual_question(question, conversation_history)
    loaded_tool = tool
    if loaded_tool is None:
        loader = tool_loader or _load_tool_from_db
        try:
            loaded_tool = loader(allowed_categories)
        except Exception:
            loaded_tool = None

    plan = plan_question(contextual_question, loaded_tool)
    warnings: list[str] = []
    tool_contexts: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    tools_used: list[str] = []
    if plan.tool_calls:
        tool_contexts, tool_results, tools_used = _execute_tool_calls(
            loaded_tool, plan, warnings, allowed_categories=allowed_categories)

    # Repli retrieval si prévu par le plan, ou si les outils prévus n'ont rien fourni.
    need_retrieval = plan.use_retrieval or (bool(plan.tool_calls) and not tool_contexts)
    passages: list[dict] = []
    if need_retrieval:
        passages = retrieve(contextual_question, k=k, category=category, mode=mode, store=store, embedder=embedder,
                            categories=allowed_categories)

    result = generate_answer(question, passages, tool_contexts=tool_contexts, llm=llm,
                             conversation_history=conversation_history)
    result["warnings"] = warnings + [w for w in result.get("warnings", []) if w not in warnings]
    result["plan"] = plan.as_dict()
    result["tool_results"] = tool_results
    result["tools_used"] = tools_used
    return result
