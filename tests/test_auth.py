"""Phase 5A : clés API, rôles, principal et contrat 401/403 de l'API (sans PostgreSQL ni Ollama)."""
import pytest
from fastapi.testclient import TestClient

from src import main
from src.auth import (Principal, categories_for_role, create_user, generate_api_key, hash_api_key,
                      normalize_categories, verify_api_key)
from src.document_management import db

QUESTION = "How many days of paid annual leave do I get?"


def _principal(username="rita", role="hr", categories=("HR", "General")):
    return Principal(username=username, role=role, allowed_categories=frozenset(categories))


def _answer_result(**overrides):
    result = {
        "answer": "24 working days [1].", "refused": False,
        "sources": [{"n": 1, "document_id": "handbook", "title": "Employee Handbook", "section": "Annual leave",
                     "page_start": 3, "page_end": 3, "source_type": "pdf",
                     "citation": "Employee Handbook, p. 3, Annual leave", "score": 0.91, "tool": None}],
        "warnings": [], "model": "faux-llm", "seconds": 0.1, "prompt_tokens": 10, "output_tokens": 5,
        "tools_used": [], "plan": {"use_retrieval": True, "tool_calls": [], "reason": ""},
        "tool_results": [],
    }
    result.update(overrides)
    return result


# --- Primitive d'authentification -----------------------------------------

def test_roles_et_categories_par_defaut():
    assert categories_for_role("admin") == frozenset({"HR", "IT", "Finance", "Projects", "General"})
    assert categories_for_role("hr") == frozenset({"HR", "General"})
    assert categories_for_role("finance") == frozenset({"Finance", "Projects", "General"})
    assert categories_for_role("it") == frozenset({"IT", "General"})
    assert categories_for_role("employee") == frozenset({"General"})
    with pytest.raises(ValueError):
        categories_for_role("super-user")


def test_normalisation_des_categories():
    assert normalize_categories("hr, General") == frozenset({"HR", "General"})
    assert normalize_categories(["IT"]) == frozenset({"IT"})
    assert normalize_categories(None) == frozenset()
    with pytest.raises(ValueError):
        normalize_categories("HR,Unknown")


def test_cle_api_aleatoire_et_hachee_sans_clair():
    raw = generate_api_key()
    hashed = hash_api_key(raw)
    assert raw.startswith("atk_") and len(raw) >= 24
    assert raw not in hashed and hashed.startswith("pbkdf2_sha256$")
    assert verify_api_key(raw, hashed) is True
    assert verify_api_key(raw + "x", hashed) is False
    assert verify_api_key("", hashed) is False
    assert verify_api_key(raw, "malformed") is False
    assert hash_api_key(raw) != hashed          # sel aléatoire : même clé, autre haché


def test_droits_du_principal():
    hr = _principal()
    assert hr.can_read("HR") and hr.can_read("General")
    assert not hr.can_read("IT") and not hr.can_read(None)
    assert hr.can_read_any({"IT", "HR"}) and not hr.can_read_any({"IT", "Finance"})
    assert hr.as_dict()["allowed_categories"] == ["General", "HR"]


def test_validation_avant_toute_base():
    with pytest.raises(ValueError):
        create_user("x", "hr")
    with pytest.raises(ValueError):
        create_user("jdoe", "inconnu")
    with pytest.raises(ValueError):
        create_user("jdoe", "hr", allowed_categories=["Unknown"])
    with pytest.raises(ValueError):
        create_user("jdoe", "hr", api_key="trop-courte")


# --- Contrat HTTP 401 / 403 ------------------------------------------------

@pytest.fixture
def anon_client(monkeypatch):
    main.app.dependency_overrides.pop(main.require_user, None)
    monkeypatch.setattr(main, "ensure_storage", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda: None)
    with TestClient(main.app) as client:
        yield client


def test_ask_sans_cle_renvoie_401_structuire_et_request_id(anon_client):
    response = anon_client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 401
    detail = response.json()["detail"]
    assert detail["code"] == "missing_api_key" and detail["message"]
    assert response.headers["X-Request-ID"] == detail["request_id"]


def test_ask_cle_invalide_ou_desactivee_renvoie_401(anon_client, monkeypatch):
    monkeypatch.setattr(main, "authenticate", lambda raw: None)
    response = anon_client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "atk_invalide"})
    assert response.status_code == 401
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_api_key"
    assert response.headers["X-Request-ID"] == detail["request_id"]


def test_auth_indisponible_renvoie_503(anon_client, monkeypatch):
    def boom(_):
        raise RuntimeError("PostgreSQL indisponible")

    monkeypatch.setattr(main, "authenticate", boom)
    response = anon_client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "atk_quelconque"})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "auth_unavailable" and response.headers["X-Request-ID"] == detail["request_id"]


def test_documents_sans_cle_renvoie_401(anon_client):
    response = anon_client.get("/documents")
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "missing_api_key"


def test_ask_categorie_interdite_renvoie_403_sans_appeler_l_agent(anon_client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "authenticate", lambda raw: _principal())
    monkeypatch.setattr(main, "answer_with_agent", lambda *a, **k: calls.append((a, k)) or _answer_result())
    response = anon_client.post("/ask", json={"question": QUESTION, "category": "IT"},
                                headers={"X-API-Key": "atk_valide"})
    assert response.status_code == 403
    detail = response.json()["detail"]
    assert detail["code"] == "forbidden_category"
    assert response.headers["X-Request-ID"] == detail["request_id"]
    assert calls == []


def test_ask_autorise_transmet_les_categories_du_principal(anon_client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "authenticate", lambda raw: _principal())
    monkeypatch.setattr(main, "answer_with_agent",
                        lambda *a, **k: calls.append((a, k)) or _answer_result())
    response = anon_client.post("/ask", json={"question": QUESTION, "category": "HR", "debug": True},
                                headers={"X-API-Key": "atk_valide"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "24 working days [1]." and data["model"] == "faux-llm"
    assert data["tools_used"] == [] and data["debug"]["plan"]["use_retrieval"] is True
    assert calls and calls[0][1]["category"] == "HR"
    assert calls[0][1]["allowed_categories"] == frozenset({"HR", "General"})


def test_documents_liste_filtree_par_categorie(anon_client, monkeypatch):
    monkeypatch.setattr(main, "authenticate", lambda raw: _principal())
    rows = [
        {"document_id": "hr-1", "category": "HR", "original_filename": "handbook.pdf"},
        {"document_id": "it-1", "category": "IT", "original_filename": "security.pdf"},
        {"document_id": "gen-1", "category": "General", "original_filename": "profile.pdf"},
    ]
    monkeypatch.setattr(db, "list_documents", lambda category=None, status=None: list(rows))
    response = anon_client.get("/documents", headers={"X-API-Key": "atk_valide"})
    assert response.status_code == 200
    assert [row["document_id"] for row in response.json()] == ["hr-1", "gen-1"]

    forbidden = anon_client.get("/documents?category=IT", headers={"X-API-Key": "atk_valide"})
    assert forbidden.status_code == 403
    assert forbidden.json()["detail"]["code"] == "forbidden_category"


def test_document_interdit_reste_introuvable_en_404(anon_client, monkeypatch):
    monkeypatch.setattr(main, "authenticate", lambda raw: _principal(role="it", categories=("IT", "General")))
    hr_row = {"document_id": "11111111-1111-1111-1111-111111111111", "category": "HR",
              "original_filename": "handbook.pdf"}
    monkeypatch.setattr(db, "get_document", lambda document_id: hr_row)
    response = anon_client.get("/documents/11111111-1111-1111-1111-111111111111",
                               headers={"X-API-Key": "atk_valide"})
    assert response.status_code == 404
    assert response.json() == {"detail": "Document introuvable."}


def test_upload_categorie_interdite_est_supprime_et_refuse(anon_client, monkeypatch):
    monkeypatch.setattr(main, "authenticate", lambda raw: _principal())
    monkeypatch.setattr(main, "AUTO_INDEX", False)
    removed = []
    row = {"document_id": "22222222-2222-2222-2222-222222222222", "category": "IT",
           "original_filename": "security.pdf"}
    monkeypatch.setattr(main, "process_upload", lambda filename, data: row)
    monkeypatch.setattr(main, "remove_document", lambda document_id: removed.append(document_id) or row)
    response = anon_client.post("/documents/upload",
                                files={"file": ("security.pdf", b"contenu", "application/pdf")},
                                headers={"X-API-Key": "atk_valide"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "forbidden_category"
    assert response.headers["X-Request-ID"] == response.json()["detail"]["request_id"]
    assert removed == [row["document_id"]]


def test_patch_vers_categorie_interdite_refuse(anon_client, monkeypatch):
    monkeypatch.setattr(main, "authenticate", lambda raw: _principal())
    row = {"document_id": "33333333-3333-3333-3333-333333333333", "category": "HR",
           "original_filename": "handbook.pdf"}
    monkeypatch.setattr(db, "get_document", lambda document_id: row)
    called = []
    monkeypatch.setattr(main, "correct_document", lambda *a, **k: called.append((a, k)) or row)
    response = anon_client.patch("/documents/33333333-3333-3333-3333-333333333333",
                                 json={"category": "IT"}, headers={"X-API-Key": "atk_valide"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "forbidden_category"
    assert called == []


def test_audit_securite_deterministe_et_sans_ecrasement(tmp_path, capsys):
    import json

    from scripts.eval_security import main_cli

    out = tmp_path / "audit.json"
    assert main_cli(["--out", str(out)]) == 0
    first = out.read_bytes()
    payload = json.loads(first)
    assert payload["summary"] == {"checks_total": 17, "passed": 17, "failed": 0, "ok": True}
    assert payload["meta"]["llm_used"] is False
    assert main_cli(["--out", str(out)]) == 1
    assert out.read_bytes() == first
    assert "aucun écrasement" in capsys.readouterr().out
