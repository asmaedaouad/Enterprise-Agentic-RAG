from datetime import date
from pathlib import Path

import pytest

from src.document_management.categorization import classify
from src.document_management.metadata import (build_metadata, detect_document_type, extract_date,
                                              extract_preview_text, extract_version,
                                              title_from_filename)
from src.document_management.validation import ValidationError, validate_file

DOCS = Path(__file__).resolve().parents[1] / "data" / "documents"


def cat(name, text=""):
    c = classify(name, title_from_filename(name), text)
    return c.category, c.category_source


@pytest.mark.parametrize("name,expected", [
    ("HR_Employee_Handbook_2026.pdf", ("HR", "filename_prefix")),
    ("IT_Security_Policy_2026.pdf", ("IT", "filename_prefix")),
    ("FIN_Expense_Policy_2026.pdf", ("Finance", "filename_prefix")),
    ("PROJ_Project_Guide_2026.pdf", ("Projects", "filename_prefix")),
    ("GEN_Company_Announcement.pdf", ("General", "filename_prefix")),
    ("hr_leave_policy.txt", ("HR", "filename_prefix")),
    ("03_HR_Procedures.pdf", ("HR", "filename_prefix")),
])
def test_prefix(name, expected):
    assert cat(name) == expected


def test_content_analysis():
    text = "Expense reimbursement and travel budget. Invoice approval for purchase orders."
    assert cat("My_New_Document.txt", text) == ("Finance", "content")


def test_unknown_goes_to_general():
    assert cat("My_New_Document.txt", "Lorem ipsum dolor sit amet.") == ("General", "default")


def test_title_from_filename():
    assert title_from_filename("02_Employee_Handbook.pdf") == "Employee Handbook"
    assert title_from_filename("HR_Employee_Handbook_2026.pdf") == "Employee Handbook"
    assert title_from_filename("FIN_Expense_Policy_v2.1.pdf") == "Expense Policy"


def test_version_and_date():
    assert extract_version("x.pdf", "Version 4.0 | Effective 1 January 2026") == "4.0"
    assert extract_version("HR_Policy_v2.1.pdf", "") == "2.1"
    assert extract_version("x.pdf", "no version here") == "1.0"
    assert extract_date("x.pdf", "Version 4.0 | Effective 1 January 2026") == date(2026, 1, 1)
    assert extract_date("Report_2026-03-05.pdf", "") == date(2026, 3, 5)
    assert extract_date("x.pdf", "Date : 05/03/2026") == date(2026, 3, 5)
    assert extract_date("x.pdf", "Lorem ipsum") is None
    assert extract_date("x.pdf", "Effective 31 February 2026") is None   # date impossible


def test_document_type():
    assert detect_document_type("a.pdf", "Employee Handbook", ".pdf") == "Handbook"
    assert detect_document_type("a.xlsx", "Budget", ".xlsx") == "Spreadsheet"


def test_existing_dataset():
    """Les 9 PDF existants : catégorie, titre, version, date, type, sous-catégorie."""
    expected = {
        "01_Company_Profile.pdf": ("General", "Company Profile", "3.1", date(2026, 10, 1), "Profile", "Company Information"),
        "02_Employee_Handbook.pdf": ("HR", "Employee Handbook", "4.0", date(2026, 1, 1), "Handbook", "Employee Policies"),
        "03_HR_Procedures.pdf": ("HR", "HR Procedures", "2.3", date(2026, 3, 1), "Procedure", "HR Procedures"),
        "04_IT_Security_Policy.pdf": ("IT", "IT Security Policy", "5.0", date(2026, 4, 1), "Policy", "Security"),
        "05_Finance_Expense_Policy.pdf": ("Finance", "Finance and Expense Policy", "3.4", date(2026, 1, 1), "Policy", "Expenses"),
        "06_Project_Management_Guide.pdf": ("Projects", "Project Management Guide", "2.0", date(2026, 6, 1), "Guide", "Project Management"),
        "Meeting_01_Project_Kickoff.pdf": ("Projects", "Meeting Minutes: Atlas Assist Project Kickoff", "1.0", date(2026, 9, 15), "Meeting Report", "Project Meetings"),
        "Meeting_02_Project_Review.pdf": ("Projects", "Meeting Minutes: Atlas Assist Project Review", "1.0", date(2026, 11, 17), "Meeting Report", "Project Meetings"),
        "Meeting_03_IT_Incident.pdf": ("IT", "Meeting Minutes: IT Incident Review", "1.0", date(2026, 11, 25), "Meeting Report", "Incident Management"),
    }
    files = list(DOCS.rglob("*.pdf"))
    assert len(files) == len(expected)
    for path in files:
        data = path.read_bytes()
        text = extract_preview_text(data, ".pdf")
        m = build_metadata("id", path.name, ".pdf", data, text)
        c = classify(m.original_filename, m.title, text)
        got = (c.category, m.title, m.version, m.document_date, m.document_type, c.subcategory)
        assert got == expected[path.name], path.name


def test_rejects_bad_extension():
    with pytest.raises(ValidationError) as e:
        validate_file("malware.exe", b"MZ...")
    assert e.value.status_code == 415


def test_rejects_empty():
    with pytest.raises(ValidationError):
        validate_file("a.txt", b"")


def test_rejects_fake_pdf():
    with pytest.raises(ValidationError) as e:
        validate_file("fake.pdf", b"this is not a pdf")
    assert e.value.status_code == 422


def test_rejects_corrupted_docx_and_xlsx():
    for name in ("x.docx", "x.xlsx"):
        with pytest.raises(ValidationError):
            validate_file(name, b"PK\x03\x04garbage")


def test_accepts_real_files():
    for path in DOCS.rglob("*.pdf"):
        assert validate_file(path.name, path.read_bytes()) == ".pdf"
    assert validate_file("a.csv", b"a,b\n1,2\n") == ".csv"
    assert validate_file("a.txt", "héllo".encode()) == ".txt"
