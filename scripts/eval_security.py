"""Audit déterministe Phase 5A : authentification, ACL retrieval, ACL outil et contrat 401/403.

Aucun LLM, aucun Ollama, aucun PostgreSQL : l'audit construit un index temporaire avec un
faux embedder, injecte des utilisateurs fictifs dans l'API et écrit un rapport horodaté.
Il ne modifie aucun résultat existant et n'écrase jamais un fichier `--out` déjà présent.

    python -m scripts.eval_security
    python -m scripts.eval_security --out data/evaluation/results/mon_audit.json
"""
import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import mock

from fastapi.testclient import TestClient

from src import main
from src.agent import orchestrator
from src.agent.orchestrator import _load_tool_from_db, answer_with_agent
from src.auth import (Principal, categories_for_role, generate_api_key, hash_api_key, verify_api_key)
from src.auth.roles import CATEGORIES, ROLES
from src.document_management import db
from src.generation.llm import LLMReply
from src.ingestion.chunking import Chunk
from src.ingestion.indexing import VectorStore
from src.retrieval.retriever import retrieve
from src.tools import StructuredDataTool

RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "results"
BASE_DIR = Path(__file__).resolve().parents[1]
SOURCES_DIR = BASE_DIR / "data" / "structured_data"
QUESTION = "How many days of paid annual leave do I get?"
ROLE_EXPECTATIONS = {
    "admin": {"HR", "IT", "Finance", "Projects", "General"},
    "hr": {"HR", "General"},
    "finance": {"Finance", "Projects", "General"},
    "it": {"IT", "General"},
    "employee": {"General"},
}


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True)
        return completed.stdout.strip() or None
    except Exception:
        return None


def _metadata(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase": "phase5a_auth_acl",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": platform.python_version(),
        "llm_used": False,
        "config": config,
    }


class _FakeEmbedder:
    """Sac de mots haché : déterministe, sans Ollama ni téléchargement."""
    model_name = "audit-faux-v1"
    dim = 256

    def _vec(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_passages(self, texts):
        return [self._vec(text) for text in texts]

    def embed_query(self, text: str):
        return self._vec(text)


class _FakeLLM:
    model_name, num_ctx = "audit-faux-llm", 4096

    def __init__(self, text="The total actual cost is EUR 561,500 [1]."):
        self.text, self.calls = text, []

    def chat(self, messages):
        self.calls.append(messages)
        return LLMReply(text=self.text, seconds=0.01, prompt_tokens=10, output_tokens=5)


def _chunk(chunk_id, document_id, title, text):
    return Chunk(chunk_id=chunk_id, document_id=document_id, title=title, section="Section",
                 page_start=1, page_end=1, chunk_index=0, text=text, n_tokens=len(text.split()))


def _audit_index(tmp_path: Path) -> VectorStore:
    store = VectorStore(path=tmp_path / "chroma", collection="security_audit")
    items = [
        ("hr-1", "hr-doc", "HR Handbook", "Employees receive 24 working days of paid annual leave.", "HR"),
        ("it-1", "it-doc", "IT Policy", "IT security approves remote access and annual leave VPN tokens.", "IT"),
        ("fin-1", "fin-doc", "Finance Policy", "Hotel and travel expenses are reimbursed after approval.", "Finance"),
        ("gen-1", "gen-doc", "Company Profile", "AtlasTech Solutions is a fictional company for annual leave tests.", "General"),
    ]
    for chunk_id, document_id, title, text, category in items:
        store.add_chunks([_chunk(chunk_id, document_id, title, text)], _FakeEmbedder(), category=category)
    return store


def _record(checks: list[dict], check_id: str, description: str, passed: bool,
            details: dict[str, Any] | None = None) -> None:
    checks.append({"id": check_id, "description": description, "passed": bool(passed),
                   "details": details or {}})


def _run_checks() -> list[dict]:
    checks: list[dict] = []

    # 1. Hachage des clés
    raw = generate_api_key()
    stored = hash_api_key(raw)
    _record(checks, "key_hash_no_plaintext", "La clé n'apparaît pas dans son haché et le haché est PBKDF2",
            raw.startswith("atk_") and len(raw) >= 24 and raw not in stored and stored.startswith("pbkdf2_sha256$"),
            {"key_prefix": raw[:12], "hash_algorithm": stored.split("$")[0], "iterations": int(stored.split("$")[1])})
    _record(checks, "key_verify", "La bonne clé est acceptée, une autre ou un haché malformé est refusé",
            verify_api_key(raw, stored) is True and verify_api_key(raw + "x", stored) is False
            and verify_api_key(raw, "malformed") is False,
            {"correct": verify_api_key(raw, stored)})

    # 2. Rôles et catégories
    matrix_ok = True
    observed = {}
    for role in ROLES:
        got = set(categories_for_role(role))
        observed[role] = sorted(got)
        matrix_ok &= got == ROLE_EXPECTATIONS[role]
    _record(checks, "role_matrix", "Chaque rôle donne exactement les catégories attendues", matrix_ok,
            {"observed": observed})
    unknown_ok = True
    try:
        categories_for_role("root")
        unknown_ok = False
    except ValueError:
        pass
    try:
        categories_for_role("hr")
        from src.auth.roles import normalize_categories
        normalize_categories(["HR", "Unknown"])
        unknown_ok = False
    except ValueError:
        pass
    _record(checks, "unknown_role_or_category", "Un rôle ou une catégorie inconnue est refusé", unknown_ok)

    # 3. ACL retrieval (dense + hybride)
    # Chroma garde des fichiers ouverts sous Windows : on ignore le nettoyage du dossier temporaire.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = _audit_index(Path(tmp))
        for mode in ("dense", "hybrid"):
            hits = retrieve("IT security approves annual leave", k=4, mode=mode, store=store,
                            embedder=_FakeEmbedder(), categories={"HR", "General"})
            _record(checks, f"{mode}_acl_filter",
                    f"Retrieval {mode} : seules les catégories autorisées sont renvoyées",
                    bool(hits) and {hit["category"] for hit in hits} <= {"HR", "General"},
                    {"categories": sorted({hit["category"] for hit in hits})})
            bypass = retrieve(QUESTION, k=4, mode=mode, category="IT", store=store,
                              embedder=_FakeEmbedder(), categories={"HR"})
            _record(checks, f"{mode}_no_bypass",
                    f"Retrieval {mode} : category=IT ne contourne pas une ACL limitée à HR",
                    bypass == [], {"results": len(bypass)})
        empty_dense = retrieve(QUESTION, k=4, mode="dense", store=store, embedder=_FakeEmbedder(), categories=set())
        empty_hybrid = retrieve(QUESTION, k=4, mode="hybrid", store=store, embedder=_FakeEmbedder(), categories=set())
        _record(checks, "empty_acl_no_results",
                "Une ACL vide ne renvoie aucun passage (dense et hybride)",
                empty_dense == [] and empty_hybrid == [],
                {"dense": len(empty_dense), "hybrid": len(empty_hybrid)})

    # 4. ACL de l'outil Excel
    rows = [
        {"file_type": "XLSX", "original_filename": "employees.xlsx",
         "storage_path": str(SOURCES_DIR / "employees.xlsx"), "category": "HR",
         "document_id": "doc-hr", "title": "employees"},
        {"file_type": "XLSX", "original_filename": "projects.xlsx",
         "storage_path": str(SOURCES_DIR / "projects.xlsx"), "category": "Projects",
         "document_id": "doc-p", "title": "projects"},
        {"file_type": "XLSX", "original_filename": "tasks.xlsx",
         "storage_path": str(SOURCES_DIR / "tasks.xlsx"), "category": "Projects",
         "document_id": "doc-t", "title": "tasks"},
    ]
    with mock.patch.object(db, "list_documents", lambda: rows):
        hr_tables = _load_tool_from_db({"HR"}).describe_sources()["facts"]["tables"]
        finance_tables = _load_tool_from_db({"Finance", "Projects", "General"}).describe_sources()["facts"]["tables"]
        it_tool = _load_tool_from_db({"IT"})
    _record(checks, "tool_loader_acl",
            "Le chargement de l'outil Excel ne lit que les classeurs autorisés",
            hr_tables == ["employees"] and finance_tables == ["projects", "tasks"] and it_tool is None,
            {"hr": hr_tables, "finance": finance_tables, "it_loaded": it_tool is not None})

    tool = StructuredDataTool.from_directory(SOURCES_DIR)
    captured: dict[str, Any] = {}

    def fake_retrieve(question, **kwargs):
        captured.update(kwargs)
        return [{"n": 1, "text": "Project costs are tracked in the project workbook.", "score": 0.8,
                 "citation": "Project Review, p. 1, Costs", "document_id": "review",
                 "title": "Project Review", "section": "Costs", "page_start": 1, "page_end": 1,
                 "source_type": "pdf"}]

    with mock.patch.object(orchestrator, "retrieve", fake_retrieve):
        result = answer_with_agent(
            "What is the total actual cost across the listed projects?",
            llm=_FakeLLM(), tool=tool, allowed_categories={"IT"},
        )
    forbidden = result["tool_results"] and result["tool_results"][0]["status"] == "forbidden"
    _record(checks, "forbidden_tool_fallback",
            "Un appel d'outil interdit est refusé (tool_forbidden) et le repli retrieval est filtré",
            forbidden and "tool_forbidden" in result["warnings"] and result["tools_used"] == []
            and captured.get("categories") == {"IT"},
            {"warnings": result["warnings"], "tools_used": result["tools_used"],
             "retrieval_categories": sorted(captured.get("categories") or [])})

    # 5. Contrat HTTP de l'API (faux utilisateurs et faux agent, sans PostgreSQL réel)
    hr = Principal(username="audit-hr", role="hr", allowed_categories=frozenset({"HR", "General"}))
    employee = Principal(username="audit-employee", role="employee", allowed_categories=frozenset({"General"}))
    keys = {"atk_hr": hr, "atk_employee": employee}
    docs = [
        {"document_id": "hr-1", "category": "HR", "original_filename": "handbook.pdf"},
        {"document_id": "it-1", "category": "IT", "original_filename": "security.pdf"},
        {"document_id": "gen-1", "category": "General", "original_filename": "profile.pdf"},
    ]
    api_captured: dict[str, Any] = {}

    def fake_answer(question, **kwargs):
        api_captured.update(kwargs)
        return {"answer": "24 working days [1].", "refused": False, "sources": [], "warnings": [],
                "model": "faux-llm", "seconds": 0.01, "prompt_tokens": 10, "output_tokens": 5,
                "tools_used": [], "plan": {"use_retrieval": True, "tool_calls": [], "reason": ""},
                "tool_results": []}

    # Un harnais de test peut avoir installé un utilisateur fictif : l'audit doit tester la vraie dépendance.
    previous_override = main.app.dependency_overrides.pop(main.require_user, None)
    with mock.patch.object(main, "ensure_storage", lambda: None), \
            mock.patch.object(db, "init_db", lambda: None), \
            mock.patch.object(db, "list_documents", lambda category=None, status=None: list(docs)), \
            mock.patch.object(main, "authenticate", lambda raw: keys.get(raw)), \
            mock.patch.object(main, "answer_with_agent", fake_answer):
        with TestClient(main.app) as client:
            missing = client.post("/ask", json={"question": QUESTION})
            _record(checks, "api_missing_key_401",
                    "POST /ask sans X-API-Key renvoie 401 structuré avec request_id",
                    missing.status_code == 401
                    and missing.json()["detail"]["code"] == "missing_api_key"
                    and missing.headers["X-Request-ID"] == missing.json()["detail"]["request_id"],
                    {"status": missing.status_code, "code": missing.json()["detail"]["code"]})

            invalid = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "atk_inconnu"})
            _record(checks, "api_invalid_key_401",
                    "POST /ask avec une clé inconnue renvoie 401 invalid_api_key",
                    invalid.status_code == 401 and invalid.json()["detail"]["code"] == "invalid_api_key",
                    {"status": invalid.status_code, "code": invalid.json()["detail"]["code"]})

            api_captured.clear()
            forbidden = client.post("/ask", json={"question": QUESTION, "category": "IT"},
                                    headers={"X-API-Key": "atk_hr"})
            _record(checks, "api_forbidden_category_403",
                    "Un utilisateur HR qui demande category=IT reçoit 403 forbidden_category",
                    forbidden.status_code == 403
                    and forbidden.json()["detail"]["code"] == "forbidden_category"
                    and not api_captured,
                    {"status": forbidden.status_code, "code": forbidden.json()["detail"]["code"],
                     "agent_called": bool(api_captured)})

            api_captured.clear()
            allowed = client.post("/ask", json={"question": QUESTION, "category": "HR"},
                                  headers={"X-API-Key": "atk_hr"})
            _record(checks, "api_authorized_ask",
                    "POST /ask autorisé renvoie 200 et transmet les catégories du principal à l'agent",
                    allowed.status_code == 200
                    and api_captured.get("allowed_categories") == frozenset({"HR", "General"}),
                    {"status": allowed.status_code,
                     "allowed_categories": sorted(api_captured.get("allowed_categories") or [])})

            listed = client.get("/documents", headers={"X-API-Key": "atk_employee"})
            _record(checks, "api_documents_filtered",
                    "GET /documents ne montre à un employé que les documents General",
                    listed.status_code == 200
                    and [row["document_id"] for row in listed.json()] == ["gen-1"],
                    {"status": listed.status_code,
                     "document_ids": [row["document_id"] for row in listed.json()]}
                    if listed.status_code == 200 else {})

            forbidden_list = client.get("/documents?category=HR",
                                        headers={"X-API-Key": "atk_employee"})
            _record(checks, "api_documents_category_403",
                    "GET /documents?category=HR pour un employé reçoit 403 forbidden_category",
                    forbidden_list.status_code == 403
                    and forbidden_list.json()["detail"]["code"] == "forbidden_category",
                    {"status": forbidden_list.status_code})

    if previous_override is not None:
        main.app.dependency_overrides[main.require_user] = previous_override
    return checks


def main_cli(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="chemin du rapport JSON (ne doit pas déjà exister)")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        print(f"Le fichier de résultat existe déjà : {args.out} (aucun écrasement).")
        return 1

    checks = _run_checks()
    passed = sum(check["passed"] for check in checks)
    output = {
        "meta": _metadata({
            "mode": "deterministic_offline_audit",
            "dataset": "temporary crafted chunks + three workbooks",
            "roles": list(ROLES),
            "categories": list(CATEGORIES),
        }),
        "summary": {
            "checks_total": len(checks),
            "passed": passed,
            "failed": len(checks) - passed,
            "ok": passed == len(checks),
        },
        "checks": checks,
    }
    out_path = args.out or (RESULTS_DIR / f"security_phase5a_{time.strftime('%Y%m%d-%H%M%S')}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audit sécurité Phase 5A : {passed}/{len(checks)} vérifications réussies")
    for check in checks:
        if not check["passed"]:
            print(f"FAIL  {check['id']}  {check['description']}  {check['details']}")
    try:
        shown = out_path.relative_to(BASE_DIR)
    except ValueError:
        shown = out_path
    print(f"Rapport enregistré : {shown}")
    return 0 if output["summary"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main_cli())
