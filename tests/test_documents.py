import re

import pandas as pd
import pdfplumber
import pytest

from helpers import DOCS, TABLES, page_texts

PDFS = sorted(DOCS.rglob("*.pdf"))
PAGES = {"01": 3, "02": 6, "03": 5, "04": 5, "05": 5, "06": 6, "Me": 2}


def text_of(name):
    return " ".join("\n".join(page_texts(next(DOCS.rglob(name + "*.pdf")))).split())


def test_nine_documents():
    assert len(PDFS) == 9


@pytest.mark.parametrize("path", PDFS, ids=lambda p: p.stem)
def test_text_extractable_and_page_count(path):
    pages = page_texts(path)
    assert len(pages) == PAGES[path.name[:2]]
    assert all(len(page.split()) > 50 for page in pages)


@pytest.mark.parametrize("path", PDFS, ids=lambda p: p.stem)
def test_title_and_numbered_sections(path):
    with pdfplumber.open(path) as pdf:
        assert pdf.metadata.get("Title")
    numbers = [int(n) for n in re.findall(r"(?m)^(\d{1,2})\. [A-Z]", "\n".join(page_texts(path)))]
    assert numbers == list(range(1, len(numbers) + 1)) and numbers


@pytest.mark.parametrize("name", ["Meeting_01", "Meeting_02", "Meeting_03"])
def test_meetings_have_decisions_and_actions(name):
    text = "\n".join(page_texts(next(DOCS.rglob(name + "*.pdf"))))
    assert "Decisions" in text
    assert re.search(r"\b(A|IA)-\d{2}\b", text)


@pytest.mark.parametrize("document, fact", [
    ("01", "165 people"), ("01", "PRJ-2026-014"),
    ("02", "24 working days"), ("03", "10 working days for more than 2 consecutive days"),
    ("04", "at least 14 characters"), ("05", "EUR 180 per night"),
    ("06", "More than 5% up to 10%"),
    ("Meeting_01", "EUR 185,000"), ("Meeting_02", "EUR 193,000"),
    ("Meeting_03", "INC-2026-0412"),
])
def test_key_facts(document, fact):
    assert fact.lower() in text_of(document).lower()


def test_meeting_actions_match_tasks():
    """Chaque action de réunion existe dans tasks.xlsx avec le même responsable."""
    tasks = pd.read_excel(TABLES / "tasks.xlsx").set_index("Source Reference")
    found = 0
    for path in DOCS.rglob("Meeting_*.pdf"):
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                for table in page.extract_tables():
                    for row in table:
                        if row and re.fullmatch(r"I?A-\d{2}", row[0] or ""):
                            ref, owner, due = row[0], " ".join(row[2].split()), row[3]
                            task = tasks.loc[ref]
                            assert task["Assignee Name"] in owner, ref
                            assert task["Due Date"] == pd.to_datetime(due), ref
                            found += 1
    assert found == 19
