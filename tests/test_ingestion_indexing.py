"""Tests de l'index Chroma avec un faux embedder (sac de mots) : ni Ollama ni modèle à télécharger."""
import hashlib
import math
import re

import pytest
from helpers import DOCS, TABLES

from src.ingestion.indexing import IndexMismatchError, VectorStore
from src.ingestion.loader import build_chunks

DIM = 512


class FakeEmbedder:
    """Vecteur = mots hachés dans 512 cases, normalisé : deux textes qui partagent des mots sont proches."""
    model_name = "faux-v1"

    def _vec(self, text):
        v = [0.0] * DIM
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class OtherEmbedder(FakeEmbedder):
    model_name = "faux-v2"


@pytest.fixture(scope="module")
def handbook():
    return build_chunks(DOCS / "hr" / "02_Employee_Handbook.pdf", "handbook", "Employee Handbook")


@pytest.fixture
def store(tmp_path):
    return VectorStore(path=tmp_path / "chroma", collection="test")


def test_ajout_et_metadonnees(store, handbook):
    assert store.add_chunks(handbook, FakeEmbedder(), category="HR") == len(handbook) > 10
    assert store.count() == store.count("handbook") == len(handbook)
    meta = store.collection.get(limit=1, include=["metadatas"])["metadatas"][0]
    assert {"document_id", "title", "section", "page_start", "page_end", "category", "citation",
            "source_type", "embedding_model"} <= set(meta)
    assert meta["category"] == "HR" and meta["source_type"] == "pdf"


def test_recherche_pdf_avec_citation(store, handbook):
    store.add_chunks(handbook, FakeEmbedder(), category="HR")
    # le faux embedder ne compare que des mots communs : on vérifie « dans les 3 premiers »
    hits = store.search("how many working days of paid annual leave", FakeEmbedder(), k=3)
    best = next(h for h in hits if "24 working days" in h["text"])
    assert best["citation"] == "Employee Handbook, p. 3, 11. Annual leave"
    assert hits[0]["score"] >= hits[-1]["score"]


def test_recherche_excel_avec_citation(store):
    store.add_chunks(build_chunks(TABLES / "projects.xlsx", "projects", "projects"), FakeEmbedder(), "Projects")
    hits = store.search("Client Portal Renewal project RAG status", FakeEmbedder(), k=2)
    best = next(h for h in hits if "Client Portal Renewal" in h["text"])
    assert best["citation"] == "projects, feuille Projects" and best["source_type"] == "xlsx"


def test_reindexer_ne_cree_pas_de_doublons(store, handbook):
    store.add_chunks(handbook, FakeEmbedder())
    store.add_chunks(handbook, FakeEmbedder())
    assert store.count() == len(handbook)


def test_filtres_categorie_et_document(store, handbook):
    store.add_chunks(handbook, FakeEmbedder(), category="HR")
    store.add_chunks(build_chunks(TABLES / "tasks.xlsx", "tasks", "tasks"), FakeEmbedder(), category="Projects")
    assert all(h["category"] == "HR" for h in store.search("leave", FakeEmbedder(), k=5, category="HR"))
    assert all(h["document_id"] == "tasks" for h in store.search("leave", FakeEmbedder(), k=5, document_id="tasks"))
    assert store.search("leave", FakeEmbedder(), category="IT") == []
    assert store.search("leave", FakeEmbedder(), category="HR", document_id="tasks") == []


def test_suppression_d_un_document(store, handbook):
    store.add_chunks(handbook, FakeEmbedder())
    store.add_chunks(build_chunks(TABLES / "tasks.xlsx", "tasks", "tasks"), FakeEmbedder())
    store.delete_document("handbook")
    assert store.count("handbook") == 0 and store.count("tasks") > 0


def test_index_vide_et_k_trop_grand(store, handbook):
    assert store.search("question", FakeEmbedder()) == []
    store.add_chunks(handbook[:3], FakeEmbedder())
    assert len(store.search("welcome", FakeEmbedder(), k=50)) == 3


def test_refuse_de_melanger_deux_modeles(store, handbook):
    store.add_chunks(handbook[:3], FakeEmbedder())
    with pytest.raises(IndexMismatchError, match="Supprime le dossier"):
        store.add_chunks(handbook[3:6], OtherEmbedder())
    with pytest.raises(IndexMismatchError):
        store.search("welcome", OtherEmbedder())


def test_l_index_persiste_sur_disque(tmp_path, handbook):
    VectorStore(path=tmp_path / "c", collection="test").add_chunks(handbook, FakeEmbedder())
    assert VectorStore(path=tmp_path / "c", collection="test").count() == len(handbook)
