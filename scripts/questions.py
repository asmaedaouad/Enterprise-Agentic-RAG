"""Les jeux de questions d'évaluation.

  base  : data/evaluation/questions_answers.json  (Q01-Q20 : 15 avec réponse, 5 sans)
  extra : data/evaluation/questions_extra.json    (X01-X31 : 26 avec réponse, 5 sans)
  all   : base + extra                            (51 questions)
Même format dans les deux fichiers : id, category, question, expected_answer, source_documents, answerable."""
import json

from src.config import BASE_DIR

EVAL_DIR = BASE_DIR / "data" / "evaluation"
FILES = {"base": EVAL_DIR / "questions_answers.json", "extra": EVAL_DIR / "questions_extra.json"}
SETS = ("base", "extra", "all")


def load_questions(which: str = "base") -> list[dict]:
    if which not in SETS:
        raise ValueError(f"jeu inconnu « {which} » : choisir parmi {SETS}.")
    names = ("base", "extra") if which == "all" else (which,)
    questions: list[dict] = []
    for name in names:
        questions += json.loads(FILES[name].read_text(encoding="utf-8"))["questions"]
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants de questions en double dans les jeux chargés.")
    return questions
