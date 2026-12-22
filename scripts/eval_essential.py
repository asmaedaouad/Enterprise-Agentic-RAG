"""Évaluation essentielle du système RAG (20 questions de base, configuration actuelle).

Mesures demandées, et seulement celles-ci :
- Retrieval : Recall@5 (moyenne des documents sources attendus retrouvés dans les 5 premiers
  segments, au niveau document) et MRR@5 (rang du premier bon document).
- Génération : Faithfulness et Answer Relevancy avec RAGAS, juge local Ollama mistral:7b et
  embeddings locaux bge-m3, sur les questions avec réponse.
- Correction des citations : réponse non refusée, aucune citation invalide, au moins un des
  documents sources attendus cité.
- Abstention appropriée : les questions sans réponse reçoivent un refus, sans invention.
- Temps de réponse moyen.

Aucun réglage RAG n'est modifié : mode hybride, k = 8 pour la génération (k = 5 comme
coupure de mesure pour Recall@5 / MRR@5), embeddings bge-m3, modèle mistral:7b.

Usage :
    python -m scripts.eval_essential
    python -m scripts.eval_essential --skip-ragas     (plus rapide, sans juge LLM)
"""

import argparse
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

from scripts.questions import load_questions
from src.agent.orchestrator import answer_with_agent
from src.config import (BASE_DIR, EMBEDDING_BACKEND, OLLAMA_EMBED_MODEL, OLLAMA_LLM_MODEL,
                        OLLAMA_URL)
from src.document_management import db
from src.generation.generator import looks_like_soft_refusal
from src.generation.llm import OllamaLLM
from src.generation.verification import strip_citations
from src.retrieval.retriever import DEFAULT_MODE, retrieve

RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"
RETRIEVAL_K = 5
GENERATION_K = 8


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True)
        return completed.stdout.strip() or None
    except Exception:
        return None


def _recall_at_5(questions: list[dict], doc_names: dict[str, str]) -> dict[str, Any]:
    """Recall@5 (document) et MRR@5 sur les questions avec réponse."""
    rows = []
    for q in questions:
        expected = set(q["source_documents"])
        if not expected:
            continue
        hits = retrieve(q["question"], k=RETRIEVAL_K, mode=DEFAULT_MODE)
        files: list[str] = []
        for hit in hits:
            name = doc_names.get(hit["document_id"], hit["document_id"])
            if name not in files:
                files.append(name)
        found = expected & set(files)
        ranks = [files.index(name) + 1 for name in found]
        rows.append({
            "id": q["id"], "expected": sorted(expected), "found_top5": files,
            "recall_at_5": len(found) / len(expected),
            "first_rank": min(ranks) if ranks else None,
        })
    n = len(rows)
    recall = sum(row["recall_at_5"] for row in rows) / n if n else 0.0
    mrr = sum(1 / row["first_rank"] for row in rows if row["first_rank"]) / n if n else 0.0
    return {
        "k": RETRIEVAL_K, "mode": DEFAULT_MODE, "n_answerable": n,
        "recall_at_5": round(recall, 4), "mrr_at_5": round(mrr, 4),
        "rows": rows,
    }


def _contexts_for(result: dict) -> list[str]:
    contexts = [str(p.get("text") or "") for p in result.get("passages", []) if p.get("text")]
    contexts += [str(c.get("text") or "") for c in result.get("tool_contexts", []) if c.get("text")]
    return contexts


def _generation_and_deterministic(questions: list[dict], doc_names: dict[str, str]) -> dict[str, Any]:
    llm = OllamaLLM()
    rows: list[dict] = []
    for q in questions:
        started = time.perf_counter()
        result = answer_with_agent(q["question"], k=GENERATION_K, mode=DEFAULT_MODE, llm=llm,
                                   allowed_categories=None)
        elapsed = round(time.perf_counter() - started, 2)
        cited_files: list[str] = []
        for source in result.get("sources", []):
            name = doc_names.get(source.get("document_id"), source.get("document_id"))
            if name and name not in cited_files:
                cited_files.append(name)
        expected = set(q["source_documents"])
        row = {
            "id": q["id"], "category": q["category"], "question": q["question"],
            "answerable": q["answerable"], "expected_answer": q["expected_answer"],
            "answer": result["answer"], "raw": result.get("raw", ""),
            "refused": result["refused"], "warnings": result.get("warnings", []),
            "sources": result.get("sources", []), "cited_files": cited_files,
            "expected_files": sorted(expected), "seconds": elapsed,
            "tools_used": result.get("tools_used", []),
            "verification": result.get("verification"),
            "contexts": _contexts_for(result),
        }
        if expected:
            row["cited_any"] = bool(expected & set(cited_files))
            row["cited_all"] = expected <= set(cited_files)
            row["citation_correct"] = (not result["refused"] and "invalid_citation" not in row["warnings"]
                                       and row["cited_any"])
        else:
            row["soft_refusal"] = (not result["refused"]) and looks_like_soft_refusal(result.get("raw", ""))
            row["abstained"] = bool(result["refused"])
        rows.append(row)
        status = "REFUS" if result["refused"] else f"{len(result.get('sources', []))} source(s)"
        print(f"{q['id']}  {elapsed:6.1f}s  {status}", flush=True)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    times = [r["seconds"] for r in rows]
    return {
        "rows": rows,
        "summary": {
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
            "wrongly_refused": sum(r["refused"] for r in answerable),
            "citation_correct": sum(r["citation_correct"] for r in answerable),
            "citation_correct_rate": round(sum(r["citation_correct"] for r in answerable) / len(answerable), 4)
            if answerable else 0.0,
            "invalid_citations": sum("invalid_citation" in r["warnings"] for r in rows),
            "abstention_correct": sum(r["abstained"] for r in unanswerable),
            "abstention_rate": round(sum(r["abstained"] for r in unanswerable) / len(unanswerable), 4)
            if unanswerable else 0.0,
            "invented": sum(not r["refused"] and not r.get("soft_refusal") for r in unanswerable),
            "latency_avg_seconds": round(sum(times) / len(times), 1) if times else 0.0,
        },
    }


def _ragas_scores(rows: list[dict]) -> dict[str, Any]:
    """Faithfulness et Answer Relevancy (RAGAS) avec le juge local Ollama."""
    warnings.filterwarnings("ignore")
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    samples = []
    sample_ids = []
    for row in rows:
        if not row["answerable"] or row["refused"] or not row["contexts"]:
            continue
        samples.append(SingleTurnSample(
            user_input=row["question"],
            response=strip_citations(row["answer"]).strip(),
            retrieved_contexts=row["contexts"],
            reference=row["expected_answer"],
        ))
        sample_ids.append(row["id"])
    if not samples:
        return {"available": False, "reason": "aucune réponse évaluable", "samples": 0,
                "faithfulness": None, "answer_relevancy": None, "per_question": []}

    llm = LangchainLLMWrapper(ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0, num_ctx=4096, num_predict=512))
    embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=OLLAMA_EMBED_MODEL))
    started = time.perf_counter()
    result = evaluate(
        EvaluationDataset(samples=samples),
        metrics=[Faithfulness(), ResponseRelevancy()],
        llm=llm, embeddings=embeddings,
        run_config=RunConfig(timeout=900, max_retries=1, max_workers=1),
        show_progress=False, raise_exceptions=False,
    )
    frame = result.to_pandas()
    per_question = []
    for index, row_id in enumerate(sample_ids):
        values = {}
        for column in ("faithfulness", "answer_relevancy"):
            value = frame.iloc[index][column] if column in frame.columns else None
            if value is None or (isinstance(value, float) and math.isnan(value)):
                values[column] = None
            else:
                values[column] = round(float(value), 4)
        per_question.append({"id": row_id, **values})

    def mean(key: str) -> float | None:
        values = [item[key] for item in per_question if item[key] is not None]
        return round(sum(values) / len(values), 4) if values else None

    return {
        "available": True,
        "metric_names": {"faithfulness": "Faithfulness", "answer_relevancy": "Answer Relevancy (ResponseRelevancy)"},
        "samples": len(samples),
        "faithfulness": mean("faithfulness"),
        "answer_relevancy": mean("answer_relevancy"),
        "seconds": round(time.perf_counter() - started, 1),
        "per_question": per_question,
    }


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-ragas", action="store_true", help="ne pas lancer le juge RAGAS (plus rapide)")
    parser.add_argument("--out", type=Path, help="chemin du rapport JSON (ne doit pas déjà exister)")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        print(f"Le fichier de résultat existe déjà : {args.out} (aucun écrasement).")
        return 1

    questions = load_questions("base")
    doc_names = {d["document_id"]: d["original_filename"] for d in db.list_documents()}
    if not doc_names:
        print("Aucun document en base : indexer les documents d'abord.")
        return 1

    print("1/3 Retrieval Recall@5 et MRR@5 (hybride, k = 5)...", flush=True)
    retrieval = _recall_at_5(questions, doc_names)
    print(f"    Recall@5 = {retrieval['recall_at_5']}  MRR@5 = {retrieval['mrr_at_5']}", flush=True)

    print("2/3 Génération : 20 questions, modèle", OLLAMA_LLM_MODEL, "(peut prendre environ 1 h sur CPU)...", flush=True)
    generation = _generation_and_deterministic(questions, doc_names)
    print(f"    Résumé : {generation['summary']}", flush=True)

    if args.skip_ragas:
        ragas = {"available": False, "reason": "ignoré par --skip-ragas",
                 "samples": 0, "faithfulness": None, "answer_relevancy": None, "per_question": []}
    else:
        print("3/3 RAGAS Faithfulness et Answer Relevancy (juge local)...", flush=True)
        ragas = _ragas_scores(generation["rows"])
        print(f"    Faithfulness = {ragas['faithfulness']}  Answer Relevancy = {ragas['answer_relevancy']}", flush=True)

    report = {
        "meta": {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "phase": "essential_evaluation",
            "git_commit": _git("rev-parse", "HEAD"),
            "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "python": platform.python_version(),
            "llm_used": not args.skip_ragas,
            "config": {
                "dataset": "base (20 questions)",
                "embedding_backend": EMBEDDING_BACKEND,
                "ollama_embed_model": OLLAMA_EMBED_MODEL,
                "ollama_llm_model": OLLAMA_LLM_MODEL,
                "ollama_url": OLLAMA_URL,
                "retrieval_mode": DEFAULT_MODE,
                "retrieval_metrics_k": RETRIEVAL_K,
                "generation_k": GENERATION_K,
                "ragas_llm_judge": OLLAMA_LLM_MODEL,
                "ragas_embeddings": OLLAMA_EMBED_MODEL,
            },
        },
        "retrieval": retrieval,
        "generation": generation,
        "ragas": ragas,
    }
    out_path = args.out or (RESULTS_DIR / f"essential_eval_{time.strftime('%Y%m%d-%H%M%S')}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        shown = out_path.relative_to(BASE_DIR)
    except ValueError:
        shown = out_path
    print(f"Rapport enregistré : {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
