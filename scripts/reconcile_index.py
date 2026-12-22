"""Contrôle de cohérence en lecture seule entre PostgreSQL et l'index Chroma.

Usage : python -m scripts.reconcile_index [--stale-minutes 30] [--json]

Retourne le code 0 si aucune incohérence critique n'est détectée, 1 sinon.
Ne modifie ni la base ni l'index : pour réparer, réindexer le document concerné
via POST /documents/{id}/index.
"""
import argparse
import json
import sys

from src.document_management import db
from src.ingestion.embeddings import get_embedder
from src.ingestion.indexing import VectorStore, _model_id
from src.ingestion.reconciliation import build_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stale-minutes", type=int, default=30,
                        help="seuil avant de signaler un document processing bloqué (défaut : 30)")
    parser.add_argument("--json", action="store_true", help="afficher le rapport JSON complet")
    args = parser.parse_args(argv)

    documents = db.list_documents()
    store = VectorStore()
    try:
        expected_model = _model_id(get_embedder())
    except Exception:
        expected_model = None

    report = build_report(documents, store, expected_model=expected_model,
                          stale_minutes=args.stale_minutes)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        summary = report["summary"]
        print(f"Documents PostgreSQL : {summary['documents']}  |  segments Chroma : {summary['chunks']}")
        print(f"Statuts : {summary['statuses']}")
        print(f"Modèles d'embeddings : {report['embedding_models']}")
        if report["ok"]:
            print("Cohérence : OK (aucune incohérence critique)")
        else:
            print(f"Cohérence : {summary['issues']} incohérence(s) critique(s)")
            for issue in report["issues"]:
                doc = f" [{issue.get('document_id')}]" if issue.get("document_id") else ""
                print(f"  - {issue['type']}{doc} : {issue['detail']}")
        if report["failed_documents"]:
            print(f"Documents en échec : {len(report['failed_documents'])}")
            for item in report["failed_documents"]:
                print(f"  - {item['document_id']} : {item.get('index_error')}")
        if report["stored_documents"]:
            print(f"Documents en attente d'indexation (stored) : {len(report['stored_documents'])}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
