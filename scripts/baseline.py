"""Capture une baseline reproductible de la configuration et du retrieval.

Usage : python -m scripts.baseline [--k 8] [--out chemin.json]

Prérequis : PostgreSQL, Ollama et l'index Chroma existant. Le script est en lecture seule
pour la base et l'index ; il écrit uniquement le fichier JSON de baseline.
La génération n'est pas relancée (environ une heure sur CPU) : les résumés des fichiers
de résultats déjà présents sont référencés dans le JSON.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

from scripts.eval_retrieval import evaluate
from scripts.questions import FILES, load_questions
from src.config import (AUTO_INDEX, BASE_DIR, CHROMA_COLLECTION, EMBEDDING_BACKEND, EMBEDDING_MODEL,
                        LLM_MAX_TOKENS, LLM_NUM_CTX, OLLAMA_EMBED_MODEL, OLLAMA_LLM_MODEL, OLLAMA_URL)
from src.generation.prompt import SYSTEM_PROMPT
from src.retrieval.retriever import DEFAULT_K, retrieve

RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"
REQUIREMENT_NAME = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==")


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True)
        return completed.stdout.strip() or None
    except Exception:
        return None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for line in (BASE_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = REQUIREMENT_NAME.match(line.strip())
        if not match:
            continue
        name = match.group(1)
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _run_retrieval(questions: list[dict], doc_names: dict[str, str], mode: str, k: int) -> dict:
    def search(question: str, k_value: int) -> list[dict]:
        return retrieve(question, k=k_value, mode=mode)

    return evaluate(questions, search, doc_names, k)


def _existing_generation_results() -> list[dict]:
    results = []
    for path in sorted(RESULTS_DIR.glob("generation_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            results.append({"file": str(path.relative_to(BASE_DIR)),
                            "error": f"{type(exc).__name__}: {exc}"})
            continue
        results.append({
            "file": str(path.relative_to(BASE_DIR)),
            "sha256": _sha256_file(path),
            "meta": data.get("meta"),
            "summary": data.get("summary"),
        })
    return results


def _print_retrieval_summary(name: str, result: dict) -> None:
    summary = result["summary"]
    n = summary["n_answerable"]
    print(f"{name:6} k={summary['k']}  any_found {summary['any_found']}/{n}"
          f"  all_found {summary['all_found']}/{n}  top1 {summary['top1']}/{n}"
          f"  MRR {summary['mrr']:.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"nombre de passages (défaut : {DEFAULT_K})")
    parser.add_argument("--out", type=Path, help="chemin de sortie du JSON")
    args = parser.parse_args(argv)
    if args.k < 1:
        sys.exit("k doit être au moins 1.")

    from src.document_management import db

    doc_names = {row["document_id"]: row["original_filename"] for row in db.list_documents()}
    if not doc_names:
        sys.exit("Aucun document en base : impossible de capturer une baseline de retrieval.")

    questions = load_questions("base")
    try:
        retrieval = {
            "dense": _run_retrieval(questions, doc_names, "dense", args.k),
            "hybrid": _run_retrieval(questions, doc_names, "hybrid", args.k),
        }
    except Exception as exc:
        sys.exit(f"Baseline de retrieval impossible ({type(exc).__name__}: {exc}).")

    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": platform.python_version(),
        "packages": _installed_versions(),
        "config": {
            "embedding_backend": EMBEDDING_BACKEND,
            "ollama_url": OLLAMA_URL,
            "ollama_embed_model": OLLAMA_EMBED_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "ollama_llm_model": OLLAMA_LLM_MODEL,
            "llm_num_ctx": LLM_NUM_CTX,
            "llm_max_tokens": LLM_MAX_TOKENS,
            "chroma_collection": CHROMA_COLLECTION,
            "auto_index": AUTO_INDEX,
        },
        "prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "datasets_sha256": {name: _sha256_file(path) for name, path in FILES.items()},
        "set": "base",
        "k": args.k,
        "generation_rerun": False,
        "generation_note": "La génération n'a pas été relancée pendant la Phase 0 ; "
                           "les résumés des résultats enregistrés sont référencés ci-dessous.",
    }
    output = {
        "meta": meta,
        "retrieval": retrieval,
        "existing_generation_results": _existing_generation_results(),
    }

    out_path = args.out or RESULTS_DIR / f"baseline_phase0_{time.strftime('%Y%m%d-%H%M')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nBaseline de retrieval ({len(questions)} questions, base) :")
    for mode in ("dense", "hybrid"):
        _print_retrieval_summary(mode, retrieval[mode])
    print(f"\nRésultats de génération existants référencés : {len(output['existing_generation_results'])}")
    print(f"Baseline enregistrée : {out_path.relative_to(BASE_DIR) if out_path.is_relative_to(BASE_DIR) else out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
