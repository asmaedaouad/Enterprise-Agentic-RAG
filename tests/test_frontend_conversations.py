"""Phase frontend : API des conversations, questions de suivi, citations et fichiers statiques.

Sans PostgreSQL ni Ollama : l'agent et le stockage des conversations sont remplacés par
des doublures en mémoire. Le stockage PostgreSQL réel est vérifié dans test_db_integration.py.
"""
import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from src import main
from src.agent import orchestrator
from src.auth import Principal
from src.auth.roles import CATEGORIES
from src.document_management import db
from src.generation.prompt import format_conversation_history


class MemoryConversations:
    """Doublure en mémoire du module src.conversations.store."""

    def __init__(self):
        self.conversations: dict[str, dict] = {}
        self.messages: dict[str, list[dict]] = {}

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_conversation(self, username: str, title: str | None = None) -> dict:
        conversation_id = str(uuid.uuid4())
        now = self._now()
        title = " ".join(str(title or "").split())[:120] or "New conversation"
        row = {"conversation_id": conversation_id, "username": username, "title": title,
               "created_at": now, "updated_at": now}
        self.conversations[conversation_id] = row
        self.messages[conversation_id] = []
        return {**row, "message_count": 0}

    def list_conversations(self, username: str) -> list[dict]:
        rows = [row for row in self.conversations.values() if row["username"] == username]
        rows.sort(key=lambda row: row["updated_at"], reverse=True)
        return [{**row, "message_count": len(self.messages[row["conversation_id"]])} for row in rows]

    def get_conversation(self, conversation_id: str, username: str) -> dict | None:
        row = self.conversations.get(conversation_id)
        if not row or row["username"] != username:
            return None
        return dict(row)

    def rename_conversation(self, conversation_id: str, username: str, title: str) -> dict | None:
        clean = " ".join(str(title or "").split())[:120]
        if not clean:
            raise ValueError("Titre vide.")
        row = self.get_conversation(conversation_id, username)
        if not row:
            return None
        row["title"] = clean
        row["updated_at"] = self._now()
        self.conversations[conversation_id] = {**self.conversations[conversation_id], **row}
        return row

    def delete_conversation(self, conversation_id: str, username: str) -> dict | None:
        row = self.get_conversation(conversation_id, username)
        if not row:
            return None
        self.conversations.pop(conversation_id, None)
        self.messages.pop(conversation_id, None)
        return row

    def list_messages(self, conversation_id: str) -> list[dict]:
        return [dict(message) for message in self.messages.get(conversation_id, [])]

    def add_message(self, conversation_id: str, role: str, content: str, *, request_id: str | None = None,
                    sources: list | None = None, warnings: list | None = None, refused: bool = False,
                    model: str | None = None, seconds: float | None = None) -> dict:
        row = {
            "message_id": str(uuid.uuid4()), "conversation_id": conversation_id, "role": role,
            "content": content, "request_id": request_id, "sources": list(sources or []),
            "warnings": list(warnings or []), "refused": refused, "model": model,
            "seconds": seconds, "created_at": self._now(),
        }
        self.messages.setdefault(conversation_id, []).append(row)
        if conversation_id in self.conversations:
            self.conversations[conversation_id]["updated_at"] = row["created_at"]
        return dict(row)

    def set_title_if_default(self, conversation_id: str, question: str) -> None:
        row = self.conversations.get(conversation_id)
        if not row or row["title"] != "New conversation":
            return
        title = " ".join(str(question or "").split())[:60].strip()
        if title:
            row["title"] = title

    def insert_for_other_user(self, username: str = "autre") -> str:
        return self.create_conversation(username, "Conversation privée")["conversation_id"]


def _result(**overrides) -> dict:
    result = {
        "answer": "Les salariés ont 24 jours ouvrés de congés [1].",
        "refused": False,
        "sources": [{
            "n": 1, "document_id": "handbook", "title": "Employee Handbook",
            "section": "11. Annual leave", "page_start": 3, "page_end": 3, "source_type": "pdf",
            "citation": "Employee Handbook, p. 3, 11. Annual leave", "score": 0.82,
            "tool": None, "excerpt": "Full-time employees receive 24 working days of paid annual leave per year.",
        }],
        "warnings": [], "model": "faux-llm", "seconds": 0.4, "prompt_tokens": 100, "output_tokens": 12,
        "tools_used": [], "plan": {"use_retrieval": True, "tool_calls": [], "reason": "retrieval seul"},
        "tool_results": [], "verification": {"checked": True, "reason": "ok"},
    }
    result.update(overrides)
    return result


@pytest.fixture
def store():
    return MemoryConversations()


@pytest.fixture
def agent_calls(monkeypatch):
    calls = []

    def fake_answer(question, **kwargs):
        calls.append({"question": question, **kwargs})
        return _result()

    monkeypatch.setattr(main, "answer_with_agent", fake_answer)
    return calls


@pytest.fixture
def client(monkeypatch, store, agent_calls):
    monkeypatch.setattr(main, "ensure_storage", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda: None)
    monkeypatch.setattr(main, "conversations", store)
    with TestClient(main.app) as test_client:
        test_client.store = store
        test_client.agent_calls = agent_calls
        yield test_client


QUESTION = "Combien de jours de congés ai-je par an ?"


# --- Fichiers statiques et identité ---------------------------------------

def test_racine_redirige_vers_le_frontend_et_sert_les_fichiers(client):
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/app/"

    page = client.get("/app/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    html = page.text
    assert 'id="login-form"' in html and 'id="composer-form"' in html
    assert "/app/app.js" in html and "/app/styles.css" in html

    script = client.get("/app/app.js")
    assert script.status_code == 200
    body = script.text
    assert "X-API-Key" in body and "/auth/me" in body and "/conversations" in body
    assert "cite-btn" in body and "conversation_history" not in body  # le serveur relit l'historique
    assert client.get("/app/styles.css").status_code == 200


def test_auth_me_renvoie_l_identite_et_les_categories(client):
    response = client.get("/auth/me")
    assert response.status_code == 200
    data = response.json()
    assert data["username"] == "test-admin" and data["role"] == "admin"
    assert data["allowed_categories"] == sorted(CATEGORIES) and data["active"] is True


def test_conversations_exigent_une_cle_api(monkeypatch):
    main.app.dependency_overrides.pop(main.require_user, None)
    monkeypatch.setattr(main, "ensure_storage", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda: None)
    with TestClient(main.app) as anon:
        response = anon.get("/conversations")
        assert response.status_code == 401
        assert response.json()["detail"]["code"] == "missing_api_key"
        response = anon.post("/conversations", json={})
        assert response.status_code == 401


def test_auth_me_avec_role_restreint(monkeypatch, store):
    hr = Principal(username="rita", role="hr", allowed_categories=frozenset({"HR", "General"}))
    main.app.dependency_overrides[main.require_user] = lambda: hr
    monkeypatch.setattr(main, "ensure_storage", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda: None)
    monkeypatch.setattr(main, "conversations", store)
    with TestClient(main.app) as restricted:
        data = restricted.get("/auth/me").json()
    assert data == {"username": "rita", "role": "hr", "allowed_categories": ["General", "HR"], "active": True}


# --- Conversations multiples et historique ---------------------------------

def test_creation_liste_renommage_suppression(client):
    first = client.post("/conversations", json={})
    assert first.status_code == 201
    data = first.json()
    assert data["title"] == "New conversation" and data["message_count"] == 0
    assert data["username"] == "test-admin"

    second = client.post("/conversations", json={"title": "  Congés  2026  "}).json()
    assert second["title"] == "Congés 2026"

    listed = client.get("/conversations").json()
    assert {row["conversation_id"] for row in listed} == {data["conversation_id"], second["conversation_id"]}
    assert all("message_count" in row for row in listed)

    renamed = client.patch(f"/conversations/{data['conversation_id']}", json={"title": "Politique RH"})
    assert renamed.status_code == 200 and renamed.json()["title"] == "Politique RH"
    assert client.patch(f"/conversations/{data['conversation_id']}", json={"title": "   "}).status_code == 422

    deleted = client.delete(f"/conversations/{second['conversation_id']}")
    assert deleted.status_code == 200 and deleted.json() == {"deleted": second["conversation_id"]}
    assert client.get(f"/conversations/{second['conversation_id']}").status_code == 404
    assert client.delete(f"/conversations/{second['conversation_id']}").status_code == 404


def test_conversation_inconnue_ou_invalide_renvoie_404(client):
    assert client.get("/conversations/not-a-uuid").status_code == 404
    assert client.get(f"/conversations/{uuid.uuid4()}").status_code == 404


def test_conversation_d_un_autre_utilisateur_est_invisible(client, store):
    foreign_id = store.insert_for_other_user()
    assert client.get(f"/conversations/{foreign_id}").status_code == 404
    assert client.patch(f"/conversations/{foreign_id}", json={"title": "Vol"}).status_code == 404
    assert client.delete(f"/conversations/{foreign_id}").status_code == 404
    assert client.post(f"/conversations/{foreign_id}/messages", json={"question": QUESTION}).status_code == 404
    assert client.get("/conversations").json() == []


def test_message_enregistre_la_reponse_les_citations_et_le_titre(client, store, agent_calls):
    conversation = client.post("/conversations", json={}).json()
    conversation_id = conversation["conversation_id"]

    response = client.post(f"/conversations/{conversation_id}/messages", json={"question": QUESTION})
    assert response.status_code == 200
    data = response.json()
    assert data["conversation_id"] == conversation_id
    assert data["user_message_id"] and data["message_id"]
    assert data["answer"] == _result()["answer"] and data["refused"] is False
    source = data["sources"][0]
    assert source["n"] == 1 and source["citation"] == "Employee Handbook, p. 3, 11. Annual leave"
    assert source["excerpt"].startswith("Full-time employees")
    assert data["verification"] == {"checked": True, "reason": "ok"}
    assert agent_calls[0]["question"] == QUESTION
    assert agent_calls[0]["allowed_categories"] == frozenset(CATEGORIES)

    detail = client.get(f"/conversations/{conversation_id}").json()
    assert detail["title"] == QUESTION
    assert [message["role"] for message in detail["messages"]] == ["user", "assistant"]
    assistant = detail["messages"][1]
    assert assistant["content"] == data["answer"] and assistant["sources"][0]["n"] == 1
    assert assistant["refused"] is False and assistant["model"] == "faux-llm"

    listed = client.get("/conversations").json()
    assert listed[0]["message_count"] == 2 and listed[0]["title"] == QUESTION


def test_question_de_suivi_recoit_l_historique_de_la_conversation(client, agent_calls):
    conversation_id = client.post("/conversations", json={}).json()["conversation_id"]
    client.post(f"/conversations/{conversation_id}/messages", json={"question": QUESTION})
    follow_up = "Et pour un temps partiel ?"
    response = client.post(f"/conversations/{conversation_id}/messages", json={"question": follow_up})
    assert response.status_code == 200

    first, second = agent_calls
    assert first.get("conversation_history") == []
    history = second["conversation_history"]
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert history[0]["content"] == QUESTION
    assert history[1]["content"] == _result()["answer"]
    assert second["question"] == follow_up

    messages = client.get(f"/conversations/{conversation_id}").json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user", "assistant"]


def test_message_refuse_et_avertissements_sont_persistes(client, monkeypatch, store):
    def refuse(question, **kwargs):
        return _result(answer="Je n'ai pas trouvé cette information dans les documents de l'entreprise.",
                       refused=True, sources=[], warnings=["no_citation"],
                       verification={"checked": False, "reason": "refused"})

    monkeypatch.setattr(main, "answer_with_agent", refuse)
    conversation_id = client.post("/conversations", json={}).json()["conversation_id"]
    data = client.post(f"/conversations/{conversation_id}/messages",
                       json={"question": "Quel est le salaire du PDG ?"}).json()
    assert data["refused"] is True and data["sources"] == [] and data["warnings"] == ["no_citation"]
    stored = client.get(f"/conversations/{conversation_id}").json()["messages"][1]
    assert stored["refused"] is True and stored["warnings"] == ["no_citation"]


def test_message_applique_la_categorie_et_l_acl(client, agent_calls):
    conversation_id = client.post("/conversations", json={}).json()["conversation_id"]
    response = client.post(f"/conversations/{conversation_id}/messages",
                           json={"question": QUESTION, "category": "HR"})
    assert response.status_code == 200
    assert agent_calls[0]["category"] == "HR"

    main.app.dependency_overrides[main.require_user] = lambda: Principal(
        username="rita", role="hr", allowed_categories=frozenset({"HR", "General"}))
    rita_conversation = client.post("/conversations", json={}).json()["conversation_id"]
    forbidden = client.post(f"/conversations/{rita_conversation}/messages",
                            json={"question": QUESTION, "category": "IT"})
    assert forbidden.status_code == 403
    assert forbidden.json()["detail"]["code"] == "forbidden_category"
    assert len(agent_calls) == 1


def test_question_invalide_renvoie_422_sans_enregistrer_de_message(client, agent_calls):
    conversation_id = client.post("/conversations", json={}).json()["conversation_id"]
    response = client.post(f"/conversations/{conversation_id}/messages", json={"question": ""})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "empty" and detail["request_id"]
    assert agent_calls == []
    assert client.get(f"/conversations/{conversation_id}").json()["messages"] == []


def test_erreur_agent_renvoie_503_et_ne_persiste_rien(client, monkeypatch):
    from src.generation.llm import LLMError

    def boom(*args, **kwargs):
        raise LLMError("Modèle indisponible")

    monkeypatch.setattr(main, "answer_with_agent", boom)
    conversation_id = client.post("/conversations", json={}).json()["conversation_id"]
    response = client.post(f"/conversations/{conversation_id}/messages", json={"question": QUESTION})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "llm_error"
    assert client.get(f"/conversations/{conversation_id}").json()["messages"] == []


# --- Contexte de suivi dans le prompt --------------------------------------

def test_build_contextual_question_reprend_les_questions_precedentes():
    history = [
        {"role": "user", "content": "Qui est le manager de Leila Haddad ?"},
        {"role": "assistant", "content": "Nadia Verlaine [1]."},
        {"role": "user", "content": "Et son projet ?"},
        {"role": "assistant", "content": "Client Portal Renewal [2]."},
    ]
    contextual = orchestrator.build_contextual_question("Et pour Ravi ?", history)
    assert "manager de Leila Haddad" in contextual and "son projet" in contextual
    assert "Nadia Verlaine" not in contextual           # les réponses ne servent pas de requête
    assert contextual.endswith("Et pour Ravi ?")
    assert orchestrator.build_contextual_question("Question seule", []) == "Question seule"


def test_historique_du_prompt_est_marque_comme_non_preuve():
    history = [
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "Réponse 1 [1]."},
    ]
    formatted = format_conversation_history(history)
    assert "NOT evidence" in formatted and "User: Question 1" in formatted
    assert "Assistant: Réponse 1 [1]." in formatted
    assert format_conversation_history([]) == ""
    long_history = [{"role": "user", "content": "x" * 600} for _ in range(8)]
    truncated = format_conversation_history(long_history)
    assert truncated.count("User:") == 6 and "x" * 501 not in truncated
