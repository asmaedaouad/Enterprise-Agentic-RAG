import json

from helpers import DOCS, ROOT, TABLES


def test_evaluation_file():
    path = ROOT / "data/evaluation/questions_answers.json"
    questions = json.loads(path.read_text(encoding="utf-8"))["questions"]
    assert len(questions) == 20 and len({q["id"] for q in questions}) == 20
    files = {p.name for p in DOCS.rglob("*.pdf")} | {p.name for p in TABLES.glob("*.xlsx")}
    for q in questions:
        assert set(q["source_documents"]) <= files, q["id"]
        assert bool(q["source_documents"]) == q["answerable"], q["id"]
