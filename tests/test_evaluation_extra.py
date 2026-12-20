"""Jeu de test élargi (questions_extra.json) : chaque question est vérifiée contre les documents, pas seulement lue.
- 'evidence' : le texte qui prouve la réponse doit exister dans le(s) document(s) source (préfixe « re: » = expression régulière) ;
- 'absent_terms' : pour une question sans réponse, ces mots ne doivent figurer dans AUCUN document.
Si un document change, le test dit quelle question n'est plus valable."""
import json
import re

import pytest
from helpers import DOCS, ROOT, TABLES

from scripts.questions import FILES, load_questions
from src.ingestion.loader import build_chunks

CATEGORIES = {"simple", "multi_document", "extraction_analysis", "unanswerable"}


@pytest.fixture(scope="module")
def extra():
    return json.loads(FILES["extra"].read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def texts():
    """Texte de chaque document tel que l'extrait l'application (PDF : texte nettoyé ; Excel : une phrase par ligne)."""
    paths = sorted(DOCS.rglob("*.pdf")) + sorted(TABLES.glob("*.xlsx"))
    return {p.name: "\n".join(c.text for c in build_chunks(p, p.stem, p.stem)) for p in paths}


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def test_structure_du_fichier(extra, texts):
    questions = extra["questions"]
    assert extra["metadata"]["total_questions"] == len(questions) == 31
    ids = [q["id"] for q in questions]
    assert ids == [f"X{i:02d}" for i in range(1, 32)]
    assert sum(q["answerable"] for q in questions) == 26
    base_ids = {q["id"] for q in json.loads((ROOT / "data/evaluation/questions_answers.json").read_text("utf-8"))["questions"]}
    assert not base_ids & set(ids)                                    # pas de collision avec Q01-Q20
    for q in questions:
        assert q["category"] in CATEGORIES and q["question"].strip() and q["expected_answer"].strip(), q["id"]
        assert set(q["source_documents"]) <= set(texts), q["id"]
        assert bool(q["source_documents"]) == q["answerable"], q["id"]
        assert ("evidence" in q) == q["answerable"] and ("absent_terms" in q) == (not q["answerable"]), q["id"]


def test_chaque_reponse_est_ecrite_dans_son_document(extra, texts):
    for q in (q for q in extra["questions"] if q["answerable"]):
        for evidence in q["evidence"]:
            found = False
            for doc in q["source_documents"]:
                if evidence.startswith("re:"):
                    found = found or bool(re.search(evidence[3:], texts[doc], re.IGNORECASE | re.DOTALL))
                else:
                    found = found or _flat(evidence) in _flat(texts[doc])
            assert found, f"{q['id']} : « {evidence} » introuvable dans {q['source_documents']}"


def test_chaque_question_sans_reponse_est_vraiment_sans_reponse(extra, texts):
    for q in (q for q in extra["questions"] if not q["answerable"]):
        for term in q["absent_terms"]:
            present = [name for name, text in texts.items() if re.search(r"\b" + re.escape(term), text, re.IGNORECASE)]
            assert not present, f"{q['id']} : « {term} » apparaît dans {present}, la question a donc une réponse"


def test_chargement_des_jeux():
    assert len(load_questions("base")) == 20 and len(load_questions("extra")) == 31
    all_questions = load_questions("all")
    assert len(all_questions) == 51 and len({q["id"] for q in all_questions}) == 51
    with pytest.raises(ValueError):
        load_questions("inconnu")
