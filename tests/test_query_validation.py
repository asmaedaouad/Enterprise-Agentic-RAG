"""Étape 0 : vérification de la question avant l'embedding (sans Ollama ni base de données)."""
import json

import pytest
from helpers import ROOT, DOCS
from test_ingestion_indexing import FakeEmbedder

from src.ingestion.indexing import VectorStore
from src.ingestion.loader import build_chunks
from src.retrieval.query import MAX_QUESTION_CHARS, QuestionError, clean_question, validate_question
from src.retrieval.retriever import retrieve


@pytest.mark.parametrize("question, code", [
    ("", "empty"), ("   \n\t ", "empty"), (None, "empty"), ("\u200b\x00", "empty"),
    ("ab", "too_short"), ("??", "too_short"),
    ("???", "no_content"), ("12345", "no_content"), ("!!! 123 ???", "no_content"),
    ("et pour lui ?", "too_vague"), ("pourquoi", "too_vague"), ("Bonjour !", "too_vague"), ("why?", "too_vague"),
    ("thanks", "too_vague"), ("x" * (MAX_QUESTION_CHARS + 1), "too_long"),
])
def test_questions_refusees(question, code):
    with pytest.raises(QuestionError) as info:
        validate_question(question)
    assert info.value.code == code and isinstance(info.value, ValueError)


@pytest.mark.parametrize("question", [
    "Combien de jours de congés ai-je ?", "What is the minimum password length at AtlasTech?", "password", "CR-014-02",
    "TSK-003", "What about A-15?", "x" * MAX_QUESTION_CHARS, "Quel est le statut de Client Portal Renewal ?",
])
def test_questions_acceptees(question):
    assert validate_question(question) == question


def test_nettoyage():
    assert clean_question("  a\u200bb \x00 cd\n\n  efg\t") == "a b cd efg"
    assert clean_question("e\u0301te\u0301") == "été"                  # accents décomposés -> caractères normaux
    assert validate_question("  How   many   days of leave ?  ") == "How many days of leave ?"


def test_messages_en_francais_et_en_anglais():
    with pytest.raises(QuestionError) as info:
        validate_question("x" * 1500)
    assert "trop longue" in str(info.value) and "1500" in str(info.value)
    assert "too long" in info.value.english and "1500" in info.value.english
    with pytest.raises(QuestionError) as info:
        validate_question("")
    assert "vide" in str(info.value) and "empty" in info.value.english


def test_les_20_questions_d_evaluation_sont_acceptees():
    data = json.loads((ROOT / "data" / "evaluation" / "questions_answers.json").read_text(encoding="utf-8"))
    for q in data["questions"]:
        assert validate_question(q["question"]) == q["question"], q["id"]


class ExplodingEmbedder(FakeEmbedder):
    """Échoue si on l'utilise : prouve que la question refusée n'atteint jamais l'embedding."""
    def embed_query(self, text):
        raise AssertionError("embed_query appelé alors que la question aurait dû être refusée")


def test_question_refusee_avant_tout_embedding(tmp_path):
    store = VectorStore(path=tmp_path / "chroma", collection="test")
    store.add_chunks(build_chunks(DOCS / "hr" / "02_Employee_Handbook.pdf", "hb", "hb"), FakeEmbedder(), category="HR")
    for mode in ("dense", "hybrid"):
        for bad in ("", "et pour lui ?", "x" * 2000):
            with pytest.raises(QuestionError):
                retrieve(bad, mode=mode, store=store, embedder=ExplodingEmbedder())
    assert retrieve("annual leave days", k=2, store=store, embedder=FakeEmbedder())          # une bonne question passe toujours
