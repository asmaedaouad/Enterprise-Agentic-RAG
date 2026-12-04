import pandas as pd
import pytest

from helpers import TABLES

employees = pd.read_excel(TABLES / "employees.xlsx")
projects = pd.read_excel(TABLES / "projects.xlsx")
tasks = pd.read_excel(TABLES / "tasks.xlsx")


@pytest.mark.parametrize("frame, column, count, pattern", [
    (employees, "Employee ID", 20, r"ATS-\d{3}"),
    (projects, "Project ID", 8, r"PRJ-\d{4}-\d{3}"),
    (tasks, "Task ID", 40, r"TSK-\d{3}"),
])
def test_ids(frame, column, count, pattern):
    assert len(frame) == count
    assert frame[column].is_unique
    assert frame[column].str.fullmatch(pattern).all()


@pytest.mark.parametrize("frame, column", [
    (employees, "Manager ID"), (projects, "Sponsor ID"),
    (projects, "Project Manager ID"), (tasks, "Assignee ID"),
])
def test_employee_references(frame, column):
    assert set(frame[column].dropna()) <= set(employees["Employee ID"])


def test_task_projects_exist():
    assert set(tasks["Project ID"]) <= set(projects["Project ID"])


@pytest.mark.parametrize("frame, id_column, name_column, ref_id, ref_name, source", [
    (tasks, "Assignee ID", "Assignee Name", "Employee ID", "Full Name", employees),
    (tasks, "Project ID", "Project Name", "Project ID", "Project Name", projects),
    (projects, "Sponsor ID", "Sponsor Name", "Employee ID", "Full Name", employees),
    (projects, "Project Manager ID", "Project Manager Name", "Employee ID", "Full Name", employees),
])
def test_names_match_ids(frame, id_column, name_column, ref_id, ref_name, source):
    names = dict(zip(source[ref_id], source[ref_name]))
    assert (frame[id_column].map(names) == frame[name_column]).all()


@pytest.mark.parametrize("frame, columns", [
    (employees, ["Hire Date"]),
    (projects, ["Start Date", "Baseline End", "Forecast End"]),
    (tasks, ["Start Date", "Due Date", "Completed Date"]),
])
def test_date_columns_are_dates(frame, columns):
    for column in columns:
        assert pd.api.types.is_datetime64_any_dtype(frame[column]), column


def test_date_order():
    assert (projects["Start Date"] < projects["Baseline End"]).all()
    assert (tasks["Start Date"] <= tasks["Due Date"]).all()
    done = tasks.dropna(subset=["Completed Date"])
    assert (done["Start Date"] <= done["Completed Date"]).all()


def test_tasks_start_after_their_project():
    starts = tasks["Project ID"].map(projects.set_index("Project ID")["Start Date"])
    assert (tasks["Start Date"] >= starts).all()


def test_standard_values():
    assert set(tasks["Status"]) <= {"Not Started", "In Progress", "Blocked", "Done"}
    assert set(tasks["Priority"]) <= {"Critical", "High", "Medium", "Low"}
    assert set(projects["Stage"]) <= {"Planning", "Execution", "Closed"}
    assert set(projects["RAG Status"]) <= {"Green", "Amber", "Red", "Closed"}


def test_done_means_completed_date():
    assert ((tasks["Status"] == "Done") == tasks["Completed Date"].notna()).all()
