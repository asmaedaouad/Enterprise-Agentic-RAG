"""Note le retrieval sur les 20 questions d'évaluation (data/evaluation/questions_answers.json).
Pour chaque question qui a une réponse : le ou les bons documents sont-ils dans les k premiers segments ?
Pour les questions sans réponse : quel est le meilleur score ? (sert à fixer le seuil « je ne sais pas »).

Usage : python -m scripts.eval_retrieval                  (les 20 questions, k = 5)
        python -m scripts.eval_retrieval --k 8
        python -m scripts.eval_retrieval --ask "Combien de jours de congés ai-je ?"      (une question libre)
Prérequis : PostgreSQL et Ollama lancés, documents indexés. Ne modifie rien."""
import argparse
import json
import sys
from typing import Callable

from src.config import BASE_DIR

QUESTIONS_FILE = BASE_DIR / "data" / "evaluation" / "questions_answers.json"


def _ranked_files(hits: list[dict], doc_names: dict[str, str]) -> list[str]:
    """Noms de fichiers dans l'ordre d'apparition (sans doublons) : le document du segment n°1 vient en premier."""
    files: list[str] = []
    for hit in hits:
        name = doc_names.get(hit["document_id"], hit["document_id"])
        if name not in files:
            files.append(name)
    return files


def evaluate(questions: list[dict], search: Callable[[str, int], list[dict]], doc_names: dict[str, str],
             k: int = 5) -> dict:
    """search(question, k) -> segments (comme VectorStore.search). doc_names : document_id -> nom de fichier."""
    rows = []
    for q in questions:
        hits = search(q["question"], k)
        files = _ranked_files(hits, doc_names)
        expected = set(q["source_documents"])
        row = {"id": q["id"], "category": q["category"], "question": q["question"], "answerable": q["answerable"],
               "expected": sorted(expected), "found": files, "top_score": hits[0]["score"] if hits else 0.0}
        if expected:
            found = expected & set(files)
            row["recall"] = len(found) / len(expected)
            row["all_found"] = found == expected
            ranks = [files.index(f) + 1 for f in found]
            row["first_rank"] = min(ranks) if ranks else None      # rang du 1er bon document
        rows.append(row)

    with_answer = [r for r in rows if r["expected"]]
    without = [r for r in rows if not r["expected"]]
    summary = {
        "k": k,
        "n_answerable": len(with_answer),
        "any_found": sum(r["first_rank"] is not None for r in with_answer),            # au moins 1 bon document
        "all_found": sum(r["all_found"] for r in with_answer),                          # tous les bons documents
        "top1": sum(r["first_rank"] == 1 for r in with_answer),                         # le bon document est en tête
        "mrr": (sum(1 / r["first_rank"] for r in with_answer if r["first_rank"]) / len(with_answer))
        if with_answer else 0.0,
        "scores_answerable": [r["top_score"] for r in with_answer],
        "scores_unanswerable": [r["top_score"] for r in without],
    }
    return {"rows": rows, "summary": summary}


def _status(row: dict) -> str:
    if not row["expected"]:
        return "SANS-REPONSE"
    return "OK" if row["all_found"] else "PARTIEL" if row["recall"] > 0 else "RATE"


def print_report(result: dict) -> None:
    s = result["summary"]
    print(f"\nRetrieval : les {s['k']} meilleurs segments pour chaque question\n")
    for r in result["rows"]:
        print(f"{r['id']}  {_status(r):12} meilleur score {r['top_score']:.2f}   {r['question'][:70]}")
        if r["expected"] and not r["all_found"]:
            print(f"      attendus : {', '.join(r['expected'])}")
            print(f"      trouves  : {', '.join(r['found']) or '-'}")
    n = s["n_answerable"]
    print(f"\n--- Resume (questions avec reponse : {n}) ---")
    print(f"Au moins un bon document dans les {s['k']} premiers : {s['any_found']}/{n}")
    print(f"Tous les bons documents dans les {s['k']} premiers  : {s['all_found']}/{n}")
    print(f"Bon document en tete (rang 1)                     : {s['top1']}/{n}")
    print(f"MRR (1 = toujours en tete)                        : {s['mrr']:.2f}")
    a, u = s["scores_answerable"], s["scores_unanswerable"]
    if a and u:
        print("\n--- Pour le seuil « je ne sais pas » (meilleur score de chaque question) ---")
        print(f"Questions avec reponse : de {min(a):.2f} a {max(a):.2f}  (moyenne {sum(a) / len(a):.2f})")
        print(f"Questions sans reponse : de {min(u):.2f} a {max(u):.2f}  (moyenne {sum(u) / len(u):.2f})")
        print("Si les deux plages se chevauchent, le score seul ne suffit pas a refuser : voir etape 2.")


def _load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--ask", help="affiche les segments trouves pour une question libre")
    args = parser.parse_args(argv)

    from src.document_management import db
    from src.retrieval.retriever import retrieve

    doc_names = {d["document_id"]: d["original_filename"] for d in db.list_documents()}
    if not doc_names:
        sys.exit("Aucun document en base : lance l'API et indexe les documents d'abord.")

    if args.ask:
        for hit in retrieve(args.ask, k=args.k):
            print(f"{hit['score']:.2f}  {doc_names.get(hit['document_id'], '?')}  |  {hit['citation']}")
            print(f"      {hit['text'][:110].replace(chr(10), ' ')}...")
        return
    print_report(evaluate(_load_questions(), lambda q, k: retrieve(q, k=k), doc_names, k=args.k))


if __name__ == "__main__":
    main()
