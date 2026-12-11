"""Tests des embeddings sans Ollama ni modèle : les appels réseau sont simulés."""
import math

import httpx
import pytest

from src.ingestion import embeddings
from src.ingestion.chunking import Chunk
from src.ingestion.embeddings import EmbeddingError, OllamaEmbedder


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status_code, payload or {}, text

    def json(self):
        return self._payload


def _patch_post(monkeypatch, handler):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append((url, json))
        return handler(url, json)

    monkeypatch.setattr(embeddings.httpx, "post", fake_post)
    return calls


def _vectors(url, body):
    return FakeResponse(payload={"embeddings": [[3.0, 4.0, 0.0] for _ in body["input"]]})


def test_vecteurs_normalises_et_bon_nombre(monkeypatch):
    _patch_post(monkeypatch, _vectors)
    out = OllamaEmbedder().embed_passages(["a", "b"])
    assert len(out) == 2 and all(math.isclose(sum(x * x for x in v), 1.0) for v in out)
    assert out[0] == pytest.approx([0.6, 0.8, 0.0])


def test_decoupage_en_lots(monkeypatch):
    calls = _patch_post(monkeypatch, _vectors)
    out = OllamaEmbedder(batch_size=16).embed_passages([f"t{i}" for i in range(40)])
    assert len(out) == 40 and [len(c[1]["input"]) for c in calls] == [16, 16, 8]
    assert calls[0][0].endswith("/api/embed") and calls[0][1]["model"] == "bge-m3"


def test_liste_vide_ne_fait_aucun_appel(monkeypatch):
    calls = _patch_post(monkeypatch, _vectors)
    assert OllamaEmbedder().embed_passages([]) == [] and calls == []


def test_question_renvoie_un_seul_vecteur(monkeypatch):
    _patch_post(monkeypatch, _vectors)
    assert len(OllamaEmbedder().embed_query("question ?")) == 3


def test_ollama_eteint(monkeypatch):
    def boom(url, body):
        raise httpx.ConnectError("refusé")
    _patch_post(monkeypatch, boom)
    with pytest.raises(EmbeddingError, match="Ollama ne répond pas"):
        OllamaEmbedder().embed_query("x")


def test_modele_non_installe(monkeypatch):
    _patch_post(monkeypatch, lambda u, b: FakeResponse(404, text="model not found"))
    with pytest.raises(EmbeddingError, match="ollama pull bge-m3"):
        OllamaEmbedder().embed_query("x")


def test_nombre_de_vecteurs_incoherent(monkeypatch):
    _patch_post(monkeypatch, lambda u, b: FakeResponse(payload={"embeddings": [[1.0]]}))
    with pytest.raises(EmbeddingError, match="1 vecteurs pour 2 textes"):
        OllamaEmbedder().embed_passages(["a", "b"])


def test_choix_du_moteur(monkeypatch):
    monkeypatch.setattr(embeddings, "_default", None)
    monkeypatch.setattr(embeddings, "EMBEDDING_BACKEND", "ollama")
    assert isinstance(embeddings.get_embedder(), OllamaEmbedder)
    monkeypatch.setattr(embeddings, "_default", None)
    monkeypatch.setattr(embeddings, "EMBEDDING_BACKEND", "nimporte-quoi")
    with pytest.raises(EmbeddingError, match="inconnu"):
        embeddings.get_embedder()
    monkeypatch.setattr(embeddings, "_default", None)


def test_embed_chunks_utilise_titre_et_texte(monkeypatch):
    calls = _patch_post(monkeypatch, _vectors)
    chunk = Chunk("c1", "d", "Employee Handbook", "11. Annual leave", 3, 3, 0, "24 working days", 3)
    out = embeddings.embed_chunks([chunk], OllamaEmbedder())
    assert len(out) == 1 and calls[0][1]["input"] == ["Employee Handbook\n24 working days"]
