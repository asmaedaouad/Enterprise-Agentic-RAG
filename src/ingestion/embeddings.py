"""Phase 2 : embeddings (EF3).
Un embedding = un vecteur de nombres qui représente le sens d'un texte. On utilise le MÊME modèle
pour les segments de documents et pour les questions.

Deux moteurs, au choix (variable EMBEDDING_BACKEND dans .env) :
- "ollama" : modèle servi par Ollama (bge-m3, vecteurs de 1024 nombres). Utilisé sur ce projet, car
  Windows bloquait les bibliothèques compilées de sentence-transformers ;
- "sentence-transformers" : modèle chargé dans Python (vecteurs de 384 nombres pour multilingual-e5-small).

Attention : deux modèles donnent des vecteurs incomparables (et de tailles différentes). En changeant de
moteur ou de modèle, il faut supprimer l'index et tout réindexer."""
import math
from typing import Protocol

import httpx

from src.config import EMBEDDING_BACKEND, EMBEDDING_MODEL, OLLAMA_EMBED_MODEL, OLLAMA_URL

BACKENDS = ("ollama", "sentence-transformers")


class EmbeddingError(RuntimeError):
    """Erreur de calcul des embeddings, avec un message qui dit quoi faire."""


class EmbeddingTimeoutError(EmbeddingError):
    """Le calcul des embeddings a dépassé le délai d'attente."""


class Embedder(Protocol):
    """Interface commune : permet de brancher un faux embedder dans les tests."""
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Embeddings calculés par Ollama (bge-m3 par défaut : multilingue, sans préfixes).
    Avant : installer Ollama (https://ollama.com) puis lancer  ollama pull bge-m3"""

    def __init__(self, model_name: str = OLLAMA_EMBED_MODEL, base_url: str = OLLAMA_URL,
                 batch_size: int = 16, timeout: float = 300):
        self.model_name, self.base_url = model_name, base_url.rstrip("/")
        self.batch_size, self.timeout = batch_size, timeout

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        """Longueur 1 : la comparaison ne dépend que du sens (similarité cosinus = produit scalaire)."""
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            try:
                response = httpx.post(f"{self.base_url}/api/embed", timeout=self.timeout,
                                      json={"model": self.model_name, "input": batch})
            except httpx.ConnectError as exc:
                raise EmbeddingError("Ollama ne répond pas : lance l'application Ollama (ou « ollama serve »).") from exc
            except httpx.TimeoutException as exc:
                raise EmbeddingTimeoutError("Ollama met trop de temps à répondre (premier chargement du modèle ?). "
                                            "Réessaie.") from exc
            if response.status_code == 404:
                raise EmbeddingError(f"Modèle « {self.model_name} » introuvable : lance  ollama pull {self.model_name}")
            if response.status_code >= 400:
                raise EmbeddingError(f"Ollama a répondu {response.status_code} : {response.text[:200]}")
            embeddings = response.json().get("embeddings", [])
            if len(embeddings) != len(batch):
                raise EmbeddingError(f"Ollama a renvoyé {len(embeddings)} vecteurs pour {len(batch)} textes.")
            vectors += [self._normalize(v) for v in embeddings]
        return vectors

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


class SentenceTransformerEmbedder:
    """Modèle chargé une seule fois (au premier appel). Le premier lancement télécharge le modèle.
    Nécessite :  python -m pip install sentence-transformers"""

    def __init__(self, model_name: str = EMBEDDING_MODEL, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        # les modèles e5 attendent un préfixe « passage: » / « query: »
        self._e5 = "e5" in model_name.lower()

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer   # import tardif : démarrage rapide
            except ImportError as exc:
                raise EmbeddingError("sentence-transformers n'est pas utilisable (non installé, ou bloqué par "
                                     "Windows). Utilise EMBEDDING_BACKEND=ollama.") from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                      show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"passage: {t}" for t in texts] if self._e5 else texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}" if self._e5 else text])[0]


_default: Embedder | None = None


def get_embedder() -> Embedder:
    """Embedder choisi par EMBEDDING_BACKEND, créé une seule fois."""
    global _default
    if _default is None:
        if EMBEDDING_BACKEND == "ollama":
            _default = OllamaEmbedder()
        elif EMBEDDING_BACKEND == "sentence-transformers":
            _default = SentenceTransformerEmbedder()
        else:
            raise EmbeddingError(f"EMBEDDING_BACKEND « {EMBEDDING_BACKEND} » inconnu : choisir parmi {BACKENDS}.")
    return _default


def embed_chunks(chunks, embedder: Embedder | None = None) -> list[list[float]]:
    """Un vecteur par segment, calculé sur `embedding_text` (titre du document + texte du segment)."""
    return (embedder or get_embedder()).embed_passages([c.embedding_text for c in chunks])
