"""Planificateur déterministe de l'agent (aucun modèle de langage).

Il lit la question, reconnaît les employés/projets du classeur, les dates, les références
et quelques intentions métier (congés, projets, tâches, coûts) puis produit un plan :
  - appels à l'outil structuré Excel (arguments contrôlés),
  - retrieval nécessaire ou non (règles et explications restent dans les PDF).

En cas de doute, il retombe sur le retrieval seul : le comportement PDF existant est préservé.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from src.retrieval.bm25 import STOPWORDS, tokenize
from src.tools import ToolError

# Mots génériques exclus de la recherche de projet par mots-clés dans les tâches.
_TASK_GENERIC = STOPWORDS | frozenset("""
done not yet corrective correctives action actions task tasks tache taches incident incidents
december decembre january janvier february fevrier march mars april avril may mai june juin july juillet
august aout september septembre october octobre november novembre
2024 2025 2026 2027
""".split())

_MONTHS = {
    "january": 1, "janvier": 1, "february": 2, "fevrier": 2, "march": 3, "mars": 3,
    "april": 4, "avril": 4, "may": 5, "mai": 5, "june": 6, "juin": 6, "july": 7, "juillet": 7,
    "august": 8, "aout": 8, "september": 9, "septembre": 9, "october": 10, "octobre": 10,
    "november": 11, "novembre": 11, "december": 12, "decembre": 12,
}

_POLICY_TERMS = (
    "why", "pourquoi", "approve", "approved", "approval", "approves", "approuve", "approuvee",
    "approuver", "policy", "policies", "rule", "rules", "regle", "regles", "threshold", "thresholds",
    "seuil", "seuils", "escalate", "escalated", "escalation", "escalade", "notice", "preavis",
    "requires", "require", "required", "exige", "exigee", "eligible", "eligibility", "minimum",
    "ready", "pret", "prete",
)
_LEAVE_TERMS = ("leave", "leaves", "conges", "conge", "absence", "vacation", "holiday", "holidays",
                "solde", "remaining", "restant", "restants", "entitlement", "droit", "droits")
_MANAGER_TERMS = ("manager", "responsable", "supervisor", "superviseur", "reports to", "rattache")
_PROJECT_DETAIL_TERMS = (
    "red", "amber", "green", "rag status", "rag", "variance", "forecast", "schedule", "slip",
    "actual cost", "actual costs", "spent", "depassement", "depasse", "ecart", "ecarts", "retard",
    "cout reel", "couts reels", "prevision", "previsionnel",
)
_OVERDUE_TERMS = ("overdue", "late", "en retard", "termine en retard", "terminee en retard",
                  "termines en retard", "terminees en retard", "finished late", "completed late")
_CORRECTIVE_TERMS = ("corrective action", "corrective actions", "actions correctives", "action corrective")
_SOURCE_REF_RE = re.compile(
    r"\b(?:INC|MOM|CR)-\d{2,4}(?:-\d{2,4})?\b|\b(?:IA|A)-\d{2,3}\b", re.I)


@dataclass(frozen=True)
class ToolCall:
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    context_keys: tuple[str, ...] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "arguments": dict(self.arguments),
            "reason": self.reason,
            "context_keys": list(self.context_keys) if self.context_keys is not None else None,
        }


@dataclass(frozen=True)
class AgentPlan:
    use_retrieval: bool
    tool_calls: tuple[ToolCall, ...] = ()
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "use_retrieval": self.use_retrieval,
            "tool_calls": [call.as_dict() for call in self.tool_calls],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _Catalog:
    employees: tuple[dict[str, Any], ...] = ()
    projects: tuple[dict[str, Any], ...] = ()
    tasks: tuple[dict[str, Any], ...] = ()


def _simple(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(text.split())


def _phrase_in(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text))


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(_phrase_in(text, _simple(term)) for term in terms)


def _load_catalog(tool) -> _Catalog:
    def rows(table: str) -> tuple[dict[str, Any], ...]:
        try:
            return tuple(tool.lookup(table, limit=100)["rows"])
        except (ToolError, ValueError, AttributeError, TypeError):
            return ()

    return _Catalog(employees=rows("employees"), projects=rows("projects"), tasks=rows("tasks"))


def _match_entities(question: str, rows: tuple[dict[str, Any], ...],
                   key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    text = _simple(question)
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        identity = str(row.get(key_fields[0]) or "")
        if identity in seen:
            continue
        for field_name in key_fields:
            value = _simple(row.get(field_name))
            if len(value) >= 3 and _phrase_in(text, value):
                found.append(row)
                seen.add(identity)
                break
    return found


def _extract_dates(question: str) -> list[date]:
    """Dates ISO ou rédigées en anglais/français, dans l'ordre d'apparition."""
    matches: list[tuple[int, date]] = []
    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", question):
        try:
            matches.append((match.start(), date(int(match.group(1)), int(match.group(2)), int(match.group(3)))))
        except ValueError:
            pass
    for match in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-zÀ-ÿ]+)\.?\s+(\d{4})\b",
                             question, re.I):
        month = _MONTHS.get(_simple(match.group(2)))
        if month:
            try:
                matches.append((match.start(), date(int(match.group(3)), month, int(match.group(1)))))
            except ValueError:
                pass
    for match in re.finditer(r"\b([A-Za-zÀ-ÿ]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
                             question, re.I):
        month = _MONTHS.get(_simple(match.group(1)))
        if month:
            try:
                matches.append((match.start(), date(int(match.group(3)), month, int(match.group(2)))))
            except ValueError:
                pass
    matches.sort(key=lambda item: item[0])
    ordered: list[date] = []
    for _, value in matches:
        if value not in ordered:
            ordered.append(value)
    return ordered


def _extract_requested_days(question: str) -> int | None:
    patterns = (
        r"\b(\d{1,3})[\s-]+(?:consecutive\s+|working\s+)?days?\b",
        r"\b(\d{1,3})[\s-]+(?:consecutifs?\s+|ouvres?\s+)?jours?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            days = int(match.group(1))
            if 0 < days <= 365:
                return days
    return None


def _extract_source_references(question: str, tasks: tuple[dict[str, Any], ...]) -> list[str]:
    text = question.casefold()
    found: list[str] = []
    for task in tasks:
        value = str(task.get("Source Reference") or "").strip()
        if value and _phrase_in(_simple(question), _simple(value)) and value not in found:
            found.append(value)
    for match in _SOURCE_REF_RE.finditer(question):
        value = match.group(0)
        upper = value.upper()
        if upper not in [item.upper() for item in found]:
            found.append(value)
    return found


def _task_keyword_projects(question: str, tasks: tuple[dict[str, Any], ...]) -> list[str]:
    tokens = {token for token in tokenize(question) if len(token) >= 4 and token not in _TASK_GENERIC}
    if not tokens:
        return []
    projects: list[str] = []
    for task in tasks:
        blob = " ".join(str(task.get(column) or "") for column in
                        ("Task ID", "Task Title", "Project Name", "Source Reference", "Notes"))
        if tokens & set(tokenize(blob)):
            project = str(task.get("Project Name") or "").strip()
            if project and project not in projects:
                projects.append(project)
    return projects


def plan_question(question: str, tool=None) -> AgentPlan:
    """Construit le plan d'appels d'outil et la décision de retrieval pour une question."""
    q = _simple(question)
    catalog = _load_catalog(tool) if tool is not None else _Catalog()
    employees = _match_entities(question, catalog.employees, ("Employee ID", "Full Name"))
    projects = _match_entities(question, catalog.projects, ("Project ID", "Project Name"))

    calls: list[ToolCall] = []
    seen_calls: set[tuple[str, str]] = set()
    retrieval_reasons: list[str] = []
    tool_reasons: list[str] = []

    def add_call(tool_name: str, arguments: dict[str, Any], reason: str,
                 context_keys: tuple[str, ...] | None = None) -> None:
        key = (tool_name, repr(sorted(arguments.items())))
        if key in seen_calls:
            return
        seen_calls.add(key)
        calls.append(ToolCall(tool=tool_name, arguments=arguments, reason=reason,
                              context_keys=context_keys))
        tool_reasons.append(reason)

    leave_request_handled = False
    tasks_handled = False
    aggregate_handled = False

    # 1. Demande de congé datée (Q06) : faits Excel + règle de préavis dans les PDF.
    dates = _extract_dates(question)
    requested_days = _extract_requested_days(question)
    if (employees and _has_any(q, _LEAVE_TERMS) and requested_days is not None and len(dates) >= 2
            and _has_any(q, ("request", "requests", "demande", "submit", "submits", "starting",
                             "start", "commence", "commencer", "consecutive", "consecutifs"))):
        employee = employees[0]
        request_day, start_day = sorted(dates)[0], sorted(dates)[-1]
        if request_day < start_day:
            add_call("leave_request_facts", {
                "employee": employee["Full Name"],
                "request_date": request_day.isoformat(),
                "start_date": start_day.isoformat(),
                "requested_days": requested_days,
            }, "demande de congé : solde exact et jours ouvrés")
            retrieval_reasons.append("règle de préavis dans les documents RH")
            leave_request_handled = True

    # 2. Solde de congés d'un employé (X25).
    if employees and not leave_request_handled and _has_any(q, _LEAVE_TERMS):
        for employee in employees:
            add_call("employee_leave", {"employee": employee["Full Name"]},
                     "solde de congés exact")
        if _has_any(q, _POLICY_TERMS):
            retrieval_reasons.append("règle de congés dans les documents RH")

    # 3. Manager d'un employé (X26).
    if employees and _has_any(q, _MANAGER_TERMS) and not leave_request_handled:
        for employee in employees:
            add_call("lookup", {"table": "employees",
                                "filters": {"Full Name": employee["Full Name"]}, "limit": 1},
                     "manager de l'employé")

    # 4. Manager d'un projet (X24). On laisse les questions "sponsor + manager" au RAG documentaire.
    if (projects and _has_any(q, ("project manager", "chef de projet", "responsable du projet"))
            and not _has_any(q, ("sponsor", "sponsors", "sponsorise"))):
        for project in projects:
            add_call("lookup", {"table": "projects",
                                "filters": {"Project Name": project["Project Name"]}, "limit": 1},
                     "manager du projet")

    # 5. Détail d'un projet : statut, écarts, budget prévisionnel (Q09).
    if projects and _has_any(q, _PROJECT_DETAIL_TERMS):
        for project in projects:
            add_call("project_details", {"project": project["Project Name"]},
                     "détail et écarts recalculés du projet")
        if _has_any(q, _POLICY_TERMS):
            retrieval_reasons.append("règles de statut et d'approbation dans les PDF")

    # 6. Actions correctives / incident (Q11).
    if _has_any(q, _CORRECTIVE_TERMS) or (
            _has_any(q, ("phishing", "incident")) and _has_any(q, ("actions", "action", "task", "tasks",
                                                                   "taches", "done", "remaining", "reste"))):
        task_keys = ("as_of", "matching_tasks", "not_done", "by_status")
        references = _extract_source_references(question, catalog.tasks)
        if references:
            for reference in references:
                add_call("tasks_report", {"source_reference": reference},
                         "actions correctives liées à une référence", context_keys=task_keys)
            tasks_handled = True
        else:
            task_projects = _task_keyword_projects(question, catalog.tasks)
            for project_name in task_projects[:3]:
                add_call("tasks_report", {"project": project_name},
                         "actions correctives du projet concerné", context_keys=task_keys)
            if task_projects:
                tasks_handled = True

    # 7. Tâches en retard / terminées en retard (Q13).
    if (not tasks_handled and _has_any(q, ("task", "tasks", "tache", "taches"))
            and _has_any(q, _OVERDUE_TERMS)):
        arguments: dict[str, Any] = {}
        if len(projects) == 1:
            arguments["project"] = projects[0]["Project Name"]
        add_call("tasks_report", arguments, "tâches en retard et terminées en retard",
                 context_keys=("as_of", "matching_tasks", "overdue", "completed_late", "by_status"))
        tasks_handled = True

    # 8. Préparation / revue d'un projet à partir des tâches (Q10).
    readiness_terms = ("ready", "pilot", "pilote", "review", "revue", "current task",
                       "task list", "liste des taches", "pret")
    if (not tasks_handled and projects and _has_any(q, ("task", "tasks", "tache", "taches"))
            and _has_any(q, readiness_terms)):
        for project in projects:
            add_call("tasks_report", {"project": project["Project Name"]},
                     "état des tâches du projet pour une revue ou un pilote",
                     context_keys=("as_of", "matching_tasks", "overdue", "not_done", "by_status"))
        retrieval_reasons.append("revue, chiffres et règles dans les documents")
        tasks_handled = True

    # 9. Référence de tâche explicite (IA-03, CR-014-02...).
    if not tasks_handled and catalog.tasks and _has_any(q, ("task", "tasks", "tache", "taches", "status", "statut")):
        references = _extract_source_references(question, catalog.tasks)
        for reference in references:
            add_call("tasks_report", {"source_reference": reference},
                     "statut de tâches pour une référence explicite",
                     context_keys=("as_of", "matching_tasks", "overdue", "completed_late", "not_done", "by_status"))
            tasks_handled = True

    # 10. Coûts réels et projet le plus dépensier (Q12).
    if not aggregate_handled and _has_any(q, (
            "actual cost", "actual costs", "total actual cost", "total actual costs", "total cost",
            "total costs", "cout reel", "cout total", "couts reels", "total des couts", "total des depenses",
            "spent the most", "spent most", "depense le plus", "depensee le plus")):
        portfolio = (not projects) or _has_any(q, (
            "across", "listed projects", "tous les projets", "l'ensemble des projets",
            "ensemble des projets"))
        if portfolio:
            if _has_any(q, ("total", "how much", "combien", "sum", "somme", "actual cost")):
                add_call("aggregate", {"table": "projects", "column": "Actual Cost EUR", "operation": "sum"},
                         "total des coûts réels")
            if _has_any(q, ("most", "highest", "top", "which project", "quel projet", "le plus")):
                add_call("aggregate", {"table": "projects", "column": "Actual Cost EUR", "operation": "max"},
                         "projet au coût réel maximal")
            aggregate_handled = bool(calls)

    if not calls:
        return AgentPlan(use_retrieval=True, tool_calls=(), reason="aucune intention structurée : retrieval seul")
    use_retrieval = bool(retrieval_reasons)
    reason = " ; ".join(tool_reasons + retrieval_reasons)
    return AgentPlan(use_retrieval=use_retrieval, tool_calls=tuple(calls), reason=reason)
