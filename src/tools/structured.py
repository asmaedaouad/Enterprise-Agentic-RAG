"""Outil de données structurées Excel : lectures, filtres, agrégations et calculs exacts.

Aucun modèle de langage n'intervient : pandas/openpyxl lisent les classeurs en lecture seule et
les opérations sont limitées à des tables, colonnes et opérations connues (pas de SQL ni d'eval).
Chaque résultat contient des faits, des lignes et les références précises des feuilles/lignes
utilisées, pour que l'agent puisse répondre avec des citations vérifiables.

Ce module ne décide pas des règles écrites dans les PDF (préavis, seuils d'approbation...) :
il fournit les chiffres et les faits exacts que l'agent combine ensuite avec les passages RAG.
"""
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import BASE_DIR, STORAGE_DIR
from src.tools.dates import DateError, parse_date, working_days_between

OPERATIONS = ("sum", "mean", "min", "max", "count")
MAX_LOOKUP_LIMIT = 100

_EMPLOYEE_COLUMNS = (
    "Employee ID", "Full Name", "Job Title", "Department", "Manager ID", "Manager Name",
    "Email", "Work Pattern", "Hire Date", "Carried Over Days", "Leave Taken 2026",
    "Max Remote Days per Week", "Status", "Years of Service", "Annual Entitlement 2026",
    "Leave Remaining",
)
_PROJECT_COLUMNS = (
    "Project ID", "Project Name", "Type", "Lead Department", "Sponsor ID", "Sponsor Name",
    "Project Manager ID", "Project Manager Name", "Stage", "Start Date", "Baseline End",
    "Forecast End", "Original Budget EUR", "Approved Budget EUR", "Forecast Cost EUR",
    "Actual Cost EUR", "Tier", "Schedule Variance", "Budget Variance", "RAG Status",
)
_TASK_COLUMNS = (
    "Task ID", "Project ID", "Project Name", "Task Title", "Assignee ID", "Assignee Name",
    "Priority", "Status", "Start Date", "Due Date", "Completed Date", "Estimated Hours",
    "Source Reference", "Notes", "Overdue", "Completed Late",
)

# Liste blanche : seules ces tables et ces colonnes peuvent être lues ou agrégées.
TABLE_SPECS: dict[str, dict[str, Any]] = {
    "employees": {
        "sheet": "Employees",
        "columns": _EMPLOYEE_COLUMNS,
        "numeric_columns": ("Carried Over Days", "Leave Taken 2026", "Max Remote Days per Week",
                            "Years of Service", "Annual Entitlement 2026", "Leave Remaining"),
        "date_columns": ("Hire Date",),
        "default_sort": "Employee ID",
    },
    "projects": {
        "sheet": "Projects",
        "columns": _PROJECT_COLUMNS,
        "numeric_columns": ("Original Budget EUR", "Approved Budget EUR", "Forecast Cost EUR",
                            "Actual Cost EUR", "Schedule Variance", "Budget Variance"),
        "date_columns": ("Start Date", "Baseline End", "Forecast End"),
        "default_sort": "Project ID",
    },
    "tasks": {
        "sheet": "Tasks",
        "columns": _TASK_COLUMNS,
        "numeric_columns": ("Estimated Hours",),
        "date_columns": ("Start Date", "Due Date", "Completed Date"),
        "default_sort": "Task ID",
    },
}


class ToolError(ValueError):
    """Erreur d'utilisation d'un outil déterministe."""


class ToolInputError(ToolError):
    """Entrée invalide ou introuvable (table, colonne, personne, projet, date...)."""


@dataclass(frozen=True)
class WorkbookSource:
    """Origine d'un classeur Excel. `document_id` est renseigné quand il vient de PostgreSQL."""
    name: str
    path: Path
    filename: str | None = None
    document_id: str | None = None
    title: str | None = None

    @property
    def display_filename(self) -> str:
        return self.filename or self.path.name


@dataclass
class _Table:
    name: str
    frame: pd.DataFrame
    sheet: str
    source: WorkbookSource
    notes: dict[str, Any]
    as_of: date | None


def _norm(value: Any) -> str:
    """Normalisation douce pour comparer noms de tables/colonnes/valeurs texte."""
    if _is_missing(value):
        return ""
    return " ".join(str(value).strip().casefold().split())


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if not hasattr(missing, "__len__") else False


def _json_value(value: Any) -> Any:
    """Valeur Python sérialisable en JSON (dates ISO, NaN/NaT -> None, scalaires numpy -> Python)."""
    if _is_missing(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _cell_date(value: Any) -> date | None:
    if _is_missing(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return parse_date(value)
    except DateError as exc:
        raise ToolInputError(str(exc)) from exc


def _number(value: Any, label: str) -> int | float:
    if _is_missing(value):
        raise ToolInputError(f"Valeur numérique absente pour « {label} ».")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ToolInputError(f"Valeur numérique invalide pour « {label} » : {value!r}.") from exc
    if not math.isfinite(number):
        raise ToolInputError(f"Valeur numérique invalide pour « {label} » : {value!r}.")
    return int(number) if number.is_integer() else number


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ToolInputError(f"« {label} » doit être un entier strictement positif.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ToolInputError(f"« {label} » doit être un entier strictement positif.") from exc
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        raise ToolInputError(f"« {label} » doit être un entier strictement positif.")
    return int(number)


class StructuredDataTool:
    """Accès contrôlé aux classeurs Excel (employés, projets, tâches)."""

    def __init__(self, sources: Iterable[WorkbookSource]):
        self.sources = tuple(sources)
        if not self.sources:
            raise ToolInputError("Aucun classeur Excel fourni.")
        self._tables: dict[str, _Table] = {}
        for source in self.sources:
            self._load_source(source)

    @classmethod
    def from_directory(cls, directory: str | Path | None = None) -> "StructuredDataTool":
        """Charge les classeurs connus d'un répertoire (par défaut data/structured_data)."""
        base = Path(directory) if directory is not None else BASE_DIR / "data" / "structured_data"
        if not base.is_dir():
            raise ToolInputError(f"Répertoire de classeurs introuvable : {base}.")
        sources = []
        for path in sorted(base.glob("*.xlsx")):
            if path.name.startswith("~$"):
                continue
            key = path.stem.casefold()
            if key in TABLE_SPECS:
                sources.append(WorkbookSource(name=key, path=path.resolve(), filename=path.name))
        if not sources:
            raise ToolInputError(f"Aucun classeur Excel reconnu dans {base}.")
        return cls(sources)

    @classmethod
    def from_document_rows(cls, rows: Iterable[Mapping[str, Any]],
                           storage_dir: str | Path | None = None) -> "StructuredDataTool":
        """Construit l'outil depuis des lignes PostgreSQL (file_type = XLSX)."""
        root = Path(storage_dir) if storage_dir is not None else STORAGE_DIR
        sources = []
        for row in rows:
            if _norm(row.get("file_type")) != "xlsx":
                continue
            filename = row.get("original_filename") or Path(str(row.get("storage_path") or "")).name
            key = Path(str(filename)).stem.casefold()
            if key not in TABLE_SPECS:
                continue
            raw_path = Path(str(row.get("storage_path") or ""))
            path = raw_path if raw_path.is_absolute() else root / raw_path
            sources.append(WorkbookSource(
                name=key, path=path.resolve(), filename=str(filename),
                document_id=row.get("document_id"), title=row.get("title"),
            ))
        if not sources:
            raise ToolInputError("Aucun classeur Excel reconnu dans les documents indexés.")
        return cls(sources)

    def _load_source(self, source: WorkbookSource) -> None:
        key = source.name.casefold()
        spec = TABLE_SPECS.get(key)
        if spec is None:
            raise ToolInputError(f"Classeur non pris en charge : {source.name!r}.")
        if key in self._tables:
            raise ToolInputError(f"Classeur en double pour la table « {key} ».")
        path = Path(source.path)
        if not path.is_file():
            raise ToolInputError(f"Classeur introuvable pour « {key} » : {path}.")
        try:
            frame = pd.read_excel(path, sheet_name=spec["sheet"], engine="openpyxl")
            notes_frame = pd.read_excel(path, sheet_name="Notes", engine="openpyxl", header=None)
        except Exception as exc:
            raise ToolInputError(f"Lecture impossible de {source.display_filename} : {exc}") from exc
        missing = [column for column in spec["columns"] if column not in frame.columns]
        if missing:
            raise ToolInputError(
                f"Colonnes manquantes dans {source.display_filename} / {spec['sheet']} : {', '.join(missing)}.")
        frame = frame.loc[:, list(spec["columns"])].copy()
        # Le numéro de ligne Excel est conservé comme index : ligne 1 = en-têtes, données dès la ligne 2.
        frame.index = range(2, len(frame) + 2)
        notes: dict[str, Any] = {}
        if not notes_frame.empty and notes_frame.shape[1] >= 2:
            for _, row in notes_frame.iterrows():
                label = row.iloc[0]
                if _is_missing(label):
                    continue
                notes[str(label).strip()] = _json_value(row.iloc[1])
        as_of = None
        for label, value in notes.items():
            if _norm(label) == "as-of date" and value is not None:
                as_of = _cell_date(value)
                break
        self._tables[key] = _Table(name=key, frame=frame, sheet=spec["sheet"],
                                   source=source, notes=notes, as_of=as_of)

    def _table(self, name: str) -> _Table:
        if not isinstance(name, str) or not name.strip():
            raise ToolInputError("Nom de table absent.")
        key = _norm(name)
        if key not in TABLE_SPECS:
            raise ToolInputError(f"Table inconnue : {name!r}. Tables disponibles : {', '.join(TABLE_SPECS)}.")
        if key not in self._tables:
            raise ToolInputError(f"Table « {key} » non chargée (classeur absent).")
        return self._tables[key]

    def _column(self, table: _Table, column: str) -> str:
        if not isinstance(column, str) or not column.strip():
            raise ToolInputError("Nom de colonne absent.")
        target = _norm(column)
        for candidate in TABLE_SPECS[table.name]["columns"]:
            if _norm(candidate) == target:
                return candidate
        available = ", ".join(TABLE_SPECS[table.name]["columns"])
        raise ToolInputError(f"Colonne inconnue pour « {table.name} » : {column!r}. Colonnes : {available}.")

    def _source_entry(self, table: _Table, excel_row: int) -> dict[str, Any]:
        filename = table.source.display_filename
        entry: dict[str, Any] = {
            "filename": filename,
            "sheet": table.sheet,
            "row": int(excel_row),
            "citation": f"{filename}, feuille {table.sheet}, ligne {int(excel_row)}",
        }
        if table.source.document_id:
            entry["document_id"] = table.source.document_id
        if table.source.title:
            entry["title"] = table.source.title
        return entry

    def _rows_output(self, table: _Table, frame: pd.DataFrame) -> tuple[list[dict], list[dict]]:
        rows = [{column: _json_value(value) for column, value in row.items()}
                for _, row in frame.iterrows()]
        sources = [self._source_entry(table, excel_row) for excel_row in frame.index]
        return rows, sources

    def _apply_filters(self, table: _Table, filters: Mapping[str, Any] | None) -> pd.DataFrame:
        frame = table.frame
        if filters is None:
            return frame
        if not isinstance(filters, Mapping):
            raise ToolInputError("« filters » doit être un objet clé/valeur.")
        mask = pd.Series(True, index=frame.index)
        spec = TABLE_SPECS[table.name]
        for raw_column, expected in filters.items():
            column = self._column(table, raw_column)
            if expected is None:
                mask &= frame[column].isna()
            elif isinstance(expected, (Mapping, list, tuple, set)):
                raise ToolInputError(f"Valeur de filtre invalide pour « {column} ».")
            elif column in spec["numeric_columns"]:
                if isinstance(expected, bool):
                    raise ToolInputError(f"Valeur numérique invalide pour « {column} ».")
                try:
                    target = float(expected)
                except (TypeError, ValueError) as exc:
                    raise ToolInputError(f"Valeur numérique invalide pour « {column} » : {expected!r}.") from exc
                if not math.isfinite(target):
                    raise ToolInputError(f"Valeur numérique invalide pour « {column} » : {expected!r}.")
                mask &= pd.to_numeric(frame[column], errors="coerce") == target
            elif column in spec["date_columns"]:
                target_date = _cell_date(expected)
                mask &= frame[column].map(
                    lambda value: _cell_date(value) == target_date)
            else:
                target = _norm(expected)
                mask &= frame[column].map(_norm) == target
        return frame[mask]

    def _result(self, tool: str, facts: dict[str, Any], rows: list[dict], sources: list[dict],
                notes: list[str] | None = None) -> dict[str, Any]:
        return {"tool": tool, "facts": facts, "rows": rows, "sources": sources,
                "notes": notes or []}

    def describe_sources(self) -> dict[str, Any]:
        rows = []
        for name in TABLE_SPECS:
            table = self._tables.get(name)
            if table is None:
                continue
            spec = TABLE_SPECS[name]
            rows.append({
                "table": name,
                "filename": table.source.display_filename,
                "sheet": table.sheet,
                "row_count": int(len(table.frame)),
                "columns": list(spec["columns"]),
                "numeric_columns": list(spec["numeric_columns"]),
                "date_columns": list(spec["date_columns"]),
                "as_of": table.as_of.isoformat() if table.as_of else None,
                "document_id": table.source.document_id,
            })
        return self._result("describe_sources", {"count": len(rows), "tables": [row["table"] for row in rows]},
                            rows, [])

    def lookup(self, table: str, filters: Mapping[str, Any] | None = None, limit: int = 20) -> dict[str, Any]:
        """Recherche exacte (texte insensible à la casse) dans une table, avec un nombre de lignes borné."""
        target = self._table(table)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LOOKUP_LIMIT:
            raise ToolInputError(f"« limit » doit être un entier entre 1 et {MAX_LOOKUP_LIMIT}.")
        resolved_filters = {}
        if filters is not None:
            if not isinstance(filters, Mapping):
                raise ToolInputError("« filters » doit être un objet clé/valeur.")
            for raw_column, value in filters.items():
                column_name = self._column(target, raw_column)
                resolved_filters[column_name] = _json_value(value)
        frame = self._apply_filters(target, filters)
        if frame.empty:
            raise ToolInputError(f"Aucune ligne de « {target.name} » ne correspond aux filtres.")
        total = len(frame)
        subset = frame.head(limit)
        rows, sources = self._rows_output(target, subset)
        facts = {
            "table": target.name,
            "filters": resolved_filters,
            "count": len(rows),
            "matching_rows": total,
            "truncated": total > len(rows),
        }
        return self._result("lookup", facts, rows, sources)

    def aggregate(self, table: str, column: str, operation: str,
                  filters: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Agrégation sûre sur une colonne numérique (ou comptage d'une colonne quelconque)."""
        target = self._table(table)
        column_name = self._column(target, column)
        if not isinstance(operation, str) or _norm(operation) not in OPERATIONS:
            raise ToolInputError(f"Opération inconnue : {operation!r}. Opérations : {', '.join(OPERATIONS)}.")
        op = _norm(operation)
        spec = TABLE_SPECS[target.name]
        if op != "count" and column_name not in spec["numeric_columns"]:
            raise ToolInputError(
                f"La colonne « {column_name} » n'est pas numérique ; seule l'opération count est autorisée.")
        frame = self._apply_filters(target, filters)
        if frame.empty:
            raise ToolInputError(f"Aucune ligne de « {target.name} » ne correspond aux filtres.")
        if op == "count":
            series = frame[column_name].map(lambda value: not _is_missing(value))
            value = int(series.sum())
            used = frame[series]
        else:
            numeric = pd.to_numeric(frame[column_name], errors="coerce")
            used = frame[numeric.notna()]
            values = numeric.dropna()
            if values.empty:
                raise ToolInputError(f"Aucune valeur numérique dans « {column_name} » pour cette agrégation.")
            if op == "sum":
                value = values.sum()
            elif op == "mean":
                value = values.mean()
            elif op == "min":
                value = values.min()
            else:
                value = values.max()
            value = _json_value(value)
        rows, sources = self._rows_output(target, used)
        facts = {
            "table": target.name,
            "column": column_name,
            "operation": op,
            "value": value,
            "matching_rows": int(len(frame)),
            "used_rows": len(rows),
        }
        if op in ("min", "max"):
            extreme = used[pd.to_numeric(used[column_name], errors="coerce") == value]
            extreme_rows, _ = self._rows_output(target, extreme)
            facts["extreme_rows"] = extreme_rows
        return self._result("aggregate", facts, rows, sources)

    def _resolve_employee(self, employee: str) -> tuple[_Table, pd.Series]:
        table = self._table("employees")
        if not isinstance(employee, str) or not employee.strip():
            raise ToolInputError("Nom ou identifiant d'employé absent.")
        target = _norm(employee)
        frame = table.frame
        by_id = frame["Employee ID"].map(_norm) == target
        by_name = frame["Full Name"].map(_norm) == target
        matches = frame[by_id | by_name]
        if matches.empty:
            raise ToolInputError(f"Employé introuvable : {employee!r}.")
        if len(matches) > 1:
            raise ToolInputError(f"Employé ambigu : {employee!r} correspond à plusieurs lignes.")
        return table, matches.iloc[0]

    def _employee_leave_facts(self, table: _Table, row: pd.Series) -> dict[str, Any]:
        entitlement = _number(row["Annual Entitlement 2026"], "Annual Entitlement 2026")
        carried = _number(row["Carried Over Days"], "Carried Over Days")
        taken = _number(row["Leave Taken 2026"], "Leave Taken 2026")
        remaining = _number(row["Leave Remaining"], "Leave Remaining")
        calculated = entitlement + carried - taken
        return {
            "employee_id": _json_value(row["Employee ID"]),
            "employee_name": _json_value(row["Full Name"]),
            "as_of": table.as_of.isoformat() if table.as_of else None,
            "entitlement_days": entitlement,
            "carried_over_days": carried,
            "taken_days": taken,
            "remaining_days": remaining,
            "calculated_remaining_days": calculated,
            "reconciles": abs(calculated - remaining) < 1e-9,
        }

    def employee_leave(self, employee: str) -> dict[str, Any]:
        """Solde de congés d'un employé et réconciliation avec la colonne Leave Remaining."""
        table, row = self._resolve_employee(employee)
        facts = self._employee_leave_facts(table, row)
        rows, sources = self._rows_output(table, table.frame.loc[[row.name]])
        notes = ["Jours ouvrés arrêtés à la date as_of du classeur (voir la feuille Notes)."]
        return self._result("employee_leave", facts, rows, sources, notes)

    def leave_request_facts(self, employee: str, request_date, start_date,
                            requested_days: int) -> dict[str, Any]:
        """Faits d'une demande de congé : solde restant après demande et jours ouvrés avant le début.

        Le calcul des jours ouvrés exclut les deux bornes, ne compte que lundi-vendredi et ne
        connaît pas les jours fériés. Les règles de préavis restent dans les documents RH.
        """
        table, row = self._resolve_employee(employee)
        leave = self._employee_leave_facts(table, row)
        days = _positive_int(requested_days, "requested_days")
        try:
            request_day = parse_date(request_date)
            start_day = parse_date(start_date)
            weekdays = working_days_between(request_day, start_day)
        except DateError as exc:
            raise ToolInputError(str(exc)) from exc
        remaining = leave["remaining_days"]
        remaining_after = remaining - days
        facts = {
            "employee_id": leave["employee_id"],
            "employee_name": leave["employee_name"],
            "as_of": leave["as_of"],
            "request_date": request_day.isoformat(),
            "start_date": start_day.isoformat(),
            "requested_days": days,
            "remaining_days": remaining,
            "remaining_after_request_days": remaining_after,
            "has_enough_balance": remaining_after >= 0,
            "working_days": weekdays,
            "working_days_basis": "lundi-vendredi, bornes exclues, jours fériés non modélisés",
        }
        rows, sources = self._rows_output(table, table.frame.loc[[row.name]])
        notes = [
            "Le solde est celui du classeur à la date as_of ; la demande est déduite de ce solde.",
            "Les jours ouvrés comptent uniquement lundi-vendredi entre la demande et le début, bornes exclues ; "
            "les jours fériés ne sont pas connus.",
            "Les règles de préavis (nombre de jours exigé) figurent dans les documents RH et ne sont pas "
            "décidées par cet outil.",
        ]
        return self._result("leave_request_facts", facts, rows, sources, notes)

    @staticmethod
    def _project_row_with_calculations(row: pd.Series) -> dict[str, Any]:
        start_date = _cell_date(row["Start Date"])
        baseline_end = _cell_date(row["Baseline End"])
        forecast_end = _cell_date(row["Forecast End"])
        if start_date is None or baseline_end is None or forecast_end is None:
            raise ToolError(f"Dates incomplètes pour le projet {row['Project ID']!r}.")
        approved = _number(row["Approved Budget EUR"], "Approved Budget EUR")
        forecast_cost = _number(row["Forecast Cost EUR"], "Forecast Cost EUR")
        baseline_duration = (baseline_end - start_date).days
        slip_days = (forecast_end - baseline_end).days
        schedule_ratio = slip_days / baseline_duration if baseline_duration > 0 else None
        budget_diff = forecast_cost - approved
        budget_ratio = budget_diff / approved if approved > 0 else None
        enriched = {column: _json_value(value) for column, value in row.items()}
        enriched.update({
            "baseline_duration_days": baseline_duration,
            "schedule_slip_days": slip_days,
            "schedule_variance_computed": round(schedule_ratio, 6) if schedule_ratio is not None else None,
            "schedule_variance_pct": round(schedule_ratio * 100, 3) if schedule_ratio is not None else None,
            "budget_variance_amount_eur": _json_value(budget_diff),
            "budget_variance_computed": round(budget_ratio, 6) if budget_ratio is not None else None,
            "budget_variance_pct": round(budget_ratio * 100, 3) if budget_ratio is not None else None,
        })
        return enriched

    @staticmethod
    def _project_facts(enriched: dict[str, Any]) -> dict[str, Any]:
        return {
            "project_id": enriched["Project ID"],
            "project_name": enriched["Project Name"],
            "stage": enriched["Stage"],
            "rag_status": enriched["RAG Status"],
            "start_date": enriched["Start Date"],
            "baseline_end": enriched["Baseline End"],
            "forecast_end": enriched["Forecast End"],
            "baseline_duration_days": enriched["baseline_duration_days"],
            "schedule_slip_days": enriched["schedule_slip_days"],
            "schedule_variance": enriched["schedule_variance_computed"],
            "schedule_variance_pct": enriched["schedule_variance_pct"],
            "approved_budget_eur": enriched["Approved Budget EUR"],
            "forecast_cost_eur": enriched["Forecast Cost EUR"],
            "actual_cost_eur": enriched["Actual Cost EUR"],
            "budget_variance_amount_eur": enriched["budget_variance_amount_eur"],
            "budget_variance": enriched["budget_variance_computed"],
            "budget_variance_pct": enriched["budget_variance_pct"],
        }

    def projects_overview(self) -> dict[str, Any]:
        """Tous les projets avec écarts de planning et de budget recalculés."""
        table = self._table("projects")
        rows = []
        sources = []
        for excel_row, row in table.frame.iterrows():
            rows.append(self._project_row_with_calculations(row))
            sources.append(self._source_entry(table, excel_row))
        counts: dict[str, int] = {}
        for row in rows:
            label = str(row["RAG Status"]) if row["RAG Status"] is not None else "Unknown"
            counts[label] = counts.get(label, 0) + 1
        red_projects = [row["Project Name"] for row in rows if _norm(row["RAG Status"]) == "red"]
        facts = {"count": len(rows), "rag_status_counts": counts, "red_projects": red_projects}
        notes = [
            "Écarts recalculés à partir des dates et budgets : schedule_slip_days = Forecast End - Baseline End ; "
            "schedule_variance = écart / durée baseline ; budget_variance = "
            "(Forecast Cost - Approved Budget) / Approved Budget.",
            "Les colonnes Schedule Variance et Budget Variance du classeur restent présentes dans rows.",
        ]
        return self._result("projects_overview", facts, rows, sources, notes)

    def project_details(self, project: str) -> dict[str, Any]:
        """Détail d'un projet (par identifiant ou nom) avec écarts recalculés."""
        table = self._table("projects")
        if not isinstance(project, str) or not project.strip():
            raise ToolInputError("Identifiant ou nom de projet absent.")
        target = _norm(project)
        frame = table.frame
        matches = frame[(frame["Project ID"].map(_norm) == target) | (frame["Project Name"].map(_norm) == target)]
        if matches.empty:
            raise ToolInputError(f"Projet introuvable : {project!r}.")
        if len(matches) > 1:
            raise ToolInputError(f"Projet ambigu : {project!r} correspond à plusieurs lignes.")
        original = matches.iloc[0]
        enriched = self._project_row_with_calculations(original)
        rows = [enriched]
        sources = [self._source_entry(table, original.name)]
        facts = self._project_facts(enriched)
        notes = [
            "Écarts recalculés depuis les dates et budgets du classeur ; les colonnes d'origine restent dans rows.",
            "Les seuils et règles d'approbation (Amber/Red, comité, escalade) figurent dans les documents PDF.",
        ]
        return self._result("project_details", facts, rows, sources, notes)

    @staticmethod
    def _reference_matches(row: pd.Series, reference: str) -> bool:
        target = _norm(reference)
        source = _norm(row["Source Reference"])
        if target.endswith("-"):
            return source.startswith(target)
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(target)}(?![a-z0-9])")
        for column in ("Source Reference", "Notes", "Project Name"):
            value = _norm(row[column])
            if value and pattern.search(value):
                return True
        return False

    @staticmethod
    def _task_brief(row: pd.Series, excel_row: int) -> dict[str, Any]:
        return {
            "task_id": _json_value(row["Task ID"]),
            "task_title": _json_value(row["Task Title"]),
            "project_id": _json_value(row["Project ID"]),
            "project_name": _json_value(row["Project Name"]),
            "status": _json_value(row["Status"]),
            "priority": _json_value(row["Priority"]),
            "assignee_name": _json_value(row["Assignee Name"]),
            "due_date": _json_value(row["Due Date"]),
            "completed_date": _json_value(row["Completed Date"]),
            "source_reference": _json_value(row["Source Reference"]),
            "excel_row": int(excel_row),
        }

    def tasks_report(self, as_of=None, project: str | None = None, source_reference: str | None = None,
                     status: str | None = None) -> dict[str, Any]:
        """Tâches en retard, terminées en retard, non terminées et répartition par statut.

        Une tâche est en retard si son statut n'est pas Done et que sa date d'échéance est
        strictement antérieure à as_of (une échéance le jour as_of n'est pas en retard).
        """
        table = self._table("tasks")
        if as_of is None:
            as_of_date = table.as_of
            if as_of_date is None:
                raise ToolInputError("Date as_of absente du classeur ; fournir as_of.")
            as_of_from_caller = False
        else:
            if _is_missing(as_of):
                raise ToolInputError("Date as_of absente.")
            try:
                as_of_date = parse_date(as_of)
            except DateError as exc:
                raise ToolInputError(str(exc)) from exc
            as_of_from_caller = True

        frame = table.frame
        if project is not None:
            if not isinstance(project, str) or not project.strip():
                raise ToolInputError("Nom ou identifiant de projet absent.")
            target = _norm(project)
            frame = frame[(frame["Project ID"].map(_norm) == target)
                          | (frame["Project Name"].map(_norm) == target)]
            if frame.empty:
                raise ToolInputError(f"Projet introuvable dans les tâches : {project!r}.")
        if status is not None:
            if not isinstance(status, str) or not status.strip():
                raise ToolInputError("Statut absent.")
            target = _norm(status)
            frame = frame[frame["Status"].map(_norm) == target]
            if frame.empty:
                raise ToolInputError(f"Aucune tâche avec le statut : {status!r}.")
        if source_reference is not None:
            if not isinstance(source_reference, str) or not source_reference.strip():
                raise ToolInputError("Référence source absente.")
            matching = [index for index, row in frame.iterrows()
                        if self._reference_matches(row, source_reference)]
            frame = frame.loc[matching]
            if frame.empty:
                raise ToolInputError(f"Aucune tâche pour la référence source : {source_reference!r}.")

        rows: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        overdue: list[dict[str, Any]] = []
        completed_late: list[dict[str, Any]] = []
        not_done: list[dict[str, Any]] = []
        by_status: dict[str, int] = {}
        for excel_row, row in frame.iterrows():
            done = _norm(row["Status"]) == "done"
            due = _cell_date(row["Due Date"])
            completed = _cell_date(row["Completed Date"])
            is_overdue = (not done) and due is not None and due < as_of_date
            is_late = due is not None and completed is not None and completed > due
            enriched = {column: _json_value(value) for column, value in row.items()}
            enriched["computed_overdue"] = is_overdue
            enriched["computed_completed_late"] = is_late
            rows.append(enriched)
            sources.append(self._source_entry(table, excel_row))
            brief = self._task_brief(row, excel_row)
            if is_overdue:
                overdue.append(brief)
            if is_late:
                completed_late.append(brief)
            if not done:
                not_done.append(brief)
            label = str(_json_value(row["Status"]))
            by_status[label] = by_status.get(label, 0) + 1

        facts = {
            "as_of": as_of_date.isoformat(),
            "matching_tasks": len(rows),
            "overdue": overdue,
            "completed_late": completed_late,
            "not_done": not_done,
            "by_status": by_status,
        }
        notes = [
            ("Date as_of = " + as_of_date.isoformat()
             + (" (feuille Notes du classeur)." if not as_of_from_caller else " (fournie par l'appelant).")),
            "En retard = statut différent de Done et échéance strictement antérieure à as_of ; "
            "une échéance le jour as_of n'est pas en retard.",
            "Terminée en retard = date de fin strictement postérieure à l'échéance.",
            "source_reference cherche dans Source Reference, Notes et Project Name ; "
            "une valeur terminée par '-' filtre par préfixe de Source Reference.",
        ]
        return self._result("tasks_report", facts, rows, sources, notes)
