"""Phase 2 : index vectoriel Chroma (EF3).
Chroma stocke pour chaque segment : le vecteur, le texte et les métadonnées (document, page/feuille, section,
catégorie, citation). La recherche renvoie les segments dont le vecteur est le plus proche de la question."""
from collections.abc import Iterable
from dataclasses import asdict

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_COLLECTION, CHROMA_DIR
from src.ingestion.chunking import Chunk
from src.ingestion.embeddings import Embedder, embed_chunks, get_embedder


class IndexMismatchError(RuntimeError):
    """L'index a été construit avec un autre modèle d'embeddings : les vecteurs ne sont pas comparables."""


def _model_id(embedder: Embedder) -> str:
    return f"{type(embedder).__name__}:{getattr(embedder, 'model_name', '?')}"


def effective_categories(category: str | None,
                         categories: Iterable[str] | None) -> frozenset[str] | None:
    """Catégories réellement interrogeables.

    None signifie « aucune restriction » (scripts internes, tests). Un ensemble vide
    signifie « rien n'est autorisé » : la recherche doit renvoyer [] sans toucher Chroma.
    Le filtre demandé (`category`) est intersecté avec les droits, jamais ajouté.
    """
    if categories is None:
        return None
    allowed = set(categories)
    if category is not None:
        allowed &= {category}
    return frozenset(allowed)


def _where(category: str | None, document_id: str | None,
           allowed: frozenset[str] | None = None) -> dict | None:
    if allowed is not None:
        filters = [{"category": {"$in": sorted(allowed)}}]
        if document_id:
            filters.append({"document_id": document_id})
        return filters[0] if len(filters) == 1 else {"$and": filters}
    filters = [{key: value} for key, value in (("category", category), ("document_id", document_id)) if value]
    return None if not filters else filters[0] if len(filters) == 1 else {"$and": filters}


class VectorStore:
    def __init__(self, path=CHROMA_DIR, collection: str = CHROMA_COLLECTION):
        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        # cosine : le score est d'autant plus proche de 1 que les textes ont un sens proche
        self.collection = self.client.get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

    # ---------- écriture ----------
    def _check_model(self, embedder: Embedder) -> str:
        """Refuse de mélanger deux modèles dans le même index (sinon les résultats seraient faux, sans erreur)."""
        model = _model_id(embedder)
        existing = self.collection.get(limit=1, include=["metadatas"])["metadatas"]
        if existing and existing[0].get("embedding_model") not in (None, model):
            raise IndexMismatchError(
                f"L'index contient des vecteurs de « {existing[0]['embedding_model']} » mais l'embedder actuel est "
                f"« {model} ». Supprime le dossier de l'index (storage/chroma) puis réindexe tous les documents.")
        return model

    def add_chunks(self, chunks: list[Chunk], embedder: Embedder | None = None, category: str = "General",
                   batch_size: int = 64) -> int:
        """Vectorise et enregistre les segments (upsert : relancer ne crée pas de doublons)."""
        if not chunks:
            return 0
        embedder = embedder or get_embedder()
        model = self._check_model(embedder)
        # Tous les vecteurs sont calculés AVANT la première écriture Chroma :
        # une erreur d'embeddings ne modifie donc jamais l'index existant.
        vectors = embed_chunks(chunks, embedder)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors[i:i + batch_size],
                documents=[c.text for c in batch],
                metadatas=[{**{k: v for k, v in asdict(c).items() if k != "text"},
                            "category": category, "citation": c.citation, "embedding_model": model}
                           for c in batch])
        return len(chunks)

    def document_chunk_ids(self, document_id: str) -> list[str]:
        """Identifiants de tous les segments d'un document actuellement dans l'index."""
        return self.collection.get(where={"document_id": document_id}, include=[])["ids"]

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        """Supprime seulement les segments désignés par leurs identifiants."""
        if chunk_ids:
            self.collection.delete(ids=chunk_ids)

    def delete_document(self, document_id: str) -> None:
        """Supprime tous les segments d'un document (avant une réindexation, ou à la suppression du document)."""
        self.collection.delete(where={"document_id": document_id})

    def update_category(self, document_id: str, category: str) -> int:
        """Change la catégorie de tous les segments d'un document, sans recalculer les vecteurs."""
        got = self.collection.get(where={"document_id": document_id}, include=["metadatas"])
        if got["ids"]:
            self.collection.update(ids=got["ids"],
                                   metadatas=[{**m, "category": category} for m in got["metadatas"]])
        return len(got["ids"])

    # ---------- lecture ----------
    def count(self, document_id: str | None = None) -> int:
        if document_id is None:
            return self.collection.count()
        return len(self.collection.get(where={"document_id": document_id}, include=[])["ids"])

    def search(self, query: str, embedder: Embedder | None = None, k: int = 5,
               category: str | None = None, document_id: str | None = None,
               categories: Iterable[str] | None = None) -> list[dict]:
        """Les k segments les plus proches de la question, avec leur score et leur citation.

        `categories` restreint la recherche aux catégories autorisées (ACL) ; le filtre
        `category` demandé est intersecté avec ces droits. Avec bge-m3 les scores sont
        resserrés : seul le classement est interprétable.
        """
        allowed = effective_categories(category, categories)
        if allowed is not None and not allowed:
            return []
        if self.collection.count() == 0:
            return []
        embedder = embedder or get_embedder()
        self._check_model(embedder)
        where = _where(None if allowed is not None else category, document_id, allowed)
        result = self.collection.query(query_embeddings=[embedder.embed_query(query)],
                                       n_results=max(1, min(k, self.collection.count())), where=where)
        return [{"text": text, "score": round(1 - distance, 4), **meta}
                for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                                result["distances"][0])]
