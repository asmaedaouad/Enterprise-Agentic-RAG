"""Recherche HYBRIDE = sens (dense, Chroma) + mots (BM25), fusionnés par RRF.

RRF (Reciprocal Rank Fusion) : chaque liste donne à un segment le score 1 / (60 + rang). On additionne.
Un segment bien classé par les DEUX méthodes passe devant un segment bien classé par une seule.
On fusionne les rangs, pas les scores : cosinus et BM25 n'ont pas la même échelle.

Le champ `score` de chaque résultat reste la similarité cosinus (0 à 1) : c'est lui qui servira au seuil
« je ne sais pas ». `rrf` est le score de fusion (ne sert qu'au classement)."""
from collections.abc import Iterable

from src.ingestion.embeddings import Embedder, get_embedder
from src.ingestion.indexing import VectorStore, effective_categories
from src.retrieval.bm25 import Bm25Index

POOL = 20          # candidats pris dans chaque méthode avant fusion
RRF_K = 60         # constante classique de RRF


def rrf_fuse(*rankings: list[str], rrf_k: int = RRF_K) -> dict[str, float]:
    """rankings : listes d'identifiants, du meilleur au moins bon. Renvoie {identifiant: score RRF}."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (rrf_k + rank)
    return fused


def _where(category: str | None, document_id: str | None,
           allowed: frozenset[str] | None = None) -> dict | None:
    if allowed is not None:
        filters = [{"category": {"$in": sorted(allowed)}}]
        if document_id:
            filters.append({"document_id": document_id})
        return filters[0] if len(filters) == 1 else {"$and": filters}
    filters = [{key: value} for key, value in (("category", category), ("document_id", document_id)) if value]
    return None if not filters else filters[0] if len(filters) == 1 else {"$and": filters}


def hybrid_search(store: VectorStore, question: str, embedder: Embedder | None = None, k: int = 5,
                  category: str | None = None, document_id: str | None = None,
                  categories: Iterable[str] | None = None,
                  pool: int = POOL, rrf_k: int = RRF_K) -> list[dict]:
    """Les k meilleurs segments (dense + BM25 fusionnés), même format que VectorStore.search.

    `categories` restreint les DEUX moitiés (Chroma et BM25) aux catégories autorisées :
    filtrer seulement la recherche dense laisserait BM25 remonter un passage interdit.
    """
    allowed = effective_categories(category, categories)
    if allowed is not None and not allowed:
        return []
    collection = store.collection
    total = collection.count()
    if total == 0:
        return []
    embedder = embedder or get_embedder()
    store._check_model(embedder)
    query_vector = embedder.embed_query(question)

    # 1. recherche par le sens
    dense = collection.query(query_embeddings=[query_vector], n_results=max(1, min(pool, total)),
                             where=_where(None if allowed is not None else category, document_id, allowed),
                             include=["documents", "metadatas", "distances"])
    known = {id_: {"text": text, "meta": meta, "score": round(1 - dist, 4)}
             for id_, text, meta, dist in zip(dense["ids"][0], dense["documents"][0], dense["metadatas"][0],
                                              dense["distances"][0])}
    dense_ranking = list(dense["ids"][0])

    # 2. recherche par les mots (l'index BM25 est reconstruit à chaque question : quelques millisecondes ici)
    corpus = collection.get(include=["documents", "metadatas"])
    ids, texts, metas = corpus["ids"], corpus["documents"], corpus["metadatas"]
    index = Bm25Index([f"{m.get('title', '')} {m.get('section', '')} {t}" for t, m in zip(texts, metas)])
    allowed_indices = {i for i, m in enumerate(metas)
                       if (allowed is None or m.get("category") in allowed)
                       and (allowed is not None or not category or m.get("category") == category)
                       and (not document_id or m.get("document_id") == document_id)}
    bm25 = index.search(question, k=pool, allowed=allowed_indices)
    bm25_ranking = [ids[i] for i, _ in bm25]
    bm25_scores = {ids[i]: score for i, score in bm25}
    for i, _ in bm25:                                          # candidats BM25 que le dense n'a pas remontés
        if ids[i] not in known:
            known[ids[i]] = {"text": texts[i], "meta": metas[i], "score": None}

    # 3. fusion
    fused = rrf_fuse(dense_ranking, bm25_ranking, rrf_k=rrf_k)
    order = sorted(fused, key=lambda id_: (-fused[id_], dense_ranking.index(id_) if id_ in dense_ranking else pool))
    best = order[:k]

    # cosinus des candidats venus seulement de BM25 (vecteurs normalisés : produit scalaire = cosinus)
    missing = [id_ for id_ in best if known[id_]["score"] is None]
    if missing:
        got = collection.get(ids=missing, include=["embeddings"])
        for id_, vector in zip(got["ids"], got["embeddings"]):
            known[id_]["score"] = round(float(sum(a * b for a, b in zip(query_vector, vector))), 4)

    return [{"text": known[id_]["text"], "score": known[id_]["score"], "rrf": round(fused[id_], 5),
             "bm25": round(bm25_scores.get(id_, 0.0), 3),
             "dense_rank": dense_ranking.index(id_) + 1 if id_ in dense_ranking else None,
             "bm25_rank": bm25_ranking.index(id_) + 1 if id_ in bm25_ranking else None,
             **known[id_]["meta"]} for id_ in best]
