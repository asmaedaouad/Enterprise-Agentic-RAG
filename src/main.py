"""API de gestion documentaire et de question-réponse. Lancer :  python -m uvicorn src.main:app --reload"""
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.auth import Principal, authenticate
from src.config import AUTO_INDEX, BASE_DIR, MAX_FILE_SIZE
from src.conversations import store as conversations
from src.document_management import db
from src.document_management.upload import (correct_document, ensure_storage, process_upload,
                                            remove_document)
from src.document_management.validation import ValidationError
from src.agent.orchestrator import answer_with_agent
from src.generation.llm import LLMError, LLMTimeoutError
from src.ingestion import pipeline
from src.ingestion.embeddings import EmbeddingError, EmbeddingTimeoutError
from src.ingestion.indexing import IndexMismatchError
from src.retrieval.query import QuestionError, validate_question
from src.retrieval.retriever import DEFAULT_K, DEFAULT_MODE

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
NOT_NULLABLE = {"title", "category", "department", "document_type", "version"}
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_storage()
    db.init_db()
    yield


app = FastAPI(title="AtlasTech - Document Management", lifespan=lifespan)

FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


@app.get("/", include_in_schema=False)
def frontend_redirect():
    """Ouvre l'interface web (servie par la même API, sans serveur supplémentaire)."""
    return RedirectResponse("/app/")


class DocumentUpdate(BaseModel):
    """Correction manuelle : n'envoie que les champs à changer."""
    title: str | None = Field(default=None, min_length=1, max_length=300)
    category: Literal["HR", "IT", "Finance", "Projects", "General"] | None = None
    subcategory: str | None = Field(default=None, max_length=100)
    department: str | None = Field(default=None, min_length=1, max_length=100)
    document_type: str | None = Field(default=None, min_length=1, max_length=100)
    version: str | None = Field(default=None, min_length=1, max_length=20)
    document_date: date | None = None


class AskRequest(BaseModel):
    """Question posée à la partie online. Les bornes évitent les recherches inutilement coûteuses."""
    question: str
    k: int = Field(default=DEFAULT_K, ge=1, le=20)
    mode: Literal["dense", "hybrid"] = DEFAULT_MODE
    category: Literal["HR", "IT", "Finance", "Projects", "General"] | None = None
    debug: bool = False


class SourceOut(BaseModel):
    n: int
    document_id: str | None = None
    title: str | None = None
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    source_type: str | None = None
    citation: str | None = None
    score: float | None = None
    tool: str | None = None
    excerpt: str | None = None


class AskDebug(BaseModel):
    raw: str
    passages: list[dict]
    plan: dict | None = None
    tool_results: list[dict] = Field(default_factory=list)


class AskResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    sources: list[SourceOut]
    warnings: list[str]
    model: str | None = None
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    tools_used: list[str] = Field(default_factory=list)
    verification: dict | None = None
    debug: AskDebug | None = None


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ChatMessageRequest(BaseModel):
    question: str
    k: int = Field(default=DEFAULT_K, ge=1, le=20)
    mode: Literal["dense", "hybrid"] = DEFAULT_MODE
    category: Literal["HR", "IT", "Finance", "Projects", "General"] | None = None
    debug: bool = False


class ChatResponse(AskResponse):
    conversation_id: str
    message_id: str
    user_message_id: str


def _check_id(document_id: str) -> None:
    if not UUID_RE.match(document_id):
        raise HTTPException(422, "document_id invalide (UUID attendu).")


def _api_error(request_id: str, status_code: int, code: str, message: str) -> HTTPException:
    """Erreur API structurée : même format et même en-tête que les erreurs de /ask."""
    return HTTPException(
        status_code,
        detail={"code": code, "message": message, "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def require_user(request: Request,
                 x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Principal:
    """Dépendance FastAPI : exige une clé API active et renvoie l'utilisateur (rôle + catégories).

    Aucune route protégée ne devine l'identité : sans clé valide, l'accès est refusé avant
    toute lecture PostgreSQL de documents, tout retrieval ou tout appel d'outil.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    if not x_api_key:
        raise _api_error(request_id, 401, "missing_api_key", "En-tête X-API-Key requis.")
    try:
        principal = authenticate(x_api_key)
    except Exception:
        log.exception("auth backend unavailable request_id=%s", request_id)
        raise _api_error(request_id, 503, "auth_unavailable", "Service d'authentification indisponible.")
    if principal is None:
        raise _api_error(request_id, 401, "invalid_api_key", "Clé API invalide ou désactivée.")
    return principal


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Les erreurs de validation de /ask ont le même format structuré et un request_id que les autres erreurs."""
    if request.url.path != "/ask":
        return await request_validation_exception_handler(request, exc)
    request_id = str(uuid.uuid4())
    errors = jsonable_encoder(exc.errors())
    log.info("ask validation_error request_id=%s errors=%s", request_id, len(errors))
    return JSONResponse(
        status_code=422,
        content={"detail": {"code": "validation_error", "message": "Requête invalide.",
                            "errors": errors, "request_id": request_id}},
        headers={"X-Request-ID": request_id},
    )


@app.post("/documents/upload", status_code=201)
async def upload_document(request: Request, background: BackgroundTasks, file: UploadFile = File(...),
                          principal: Principal = Depends(require_user)):
    data = await file.read(MAX_FILE_SIZE + 1)   # on ne lit jamais plus que la limite + 1 octet
    try:
        row = process_upload(file.filename, data)
    except ValidationError as exc:
        raise HTTPException(exc.status_code, exc.message)
    if not principal.can_read(row["category"]):
        # Le document vient d'être stocké : on le retire immédiatement, sans lancer l'indexation.
        try:
            remove_document(row["document_id"])
        except Exception:
            log.exception("Nettoyage impossible du document non autorisé %s", row["document_id"])
        raise _api_error(_request_id(request), 403, "forbidden_category",
                         f"Votre rôle ne permet pas de publier un document de catégorie {row['category']}.")
    if AUTO_INDEX:      # l'indexation (embeddings) peut durer : la réponse part tout de suite, status = stored
        background.add_task(pipeline.index_document, row["document_id"])   # puis processing -> indexed | failed
    return row


@app.post("/documents/{document_id}/index", status_code=202)
def index_document(document_id: str, background: BackgroundTasks, principal: Principal = Depends(require_user)):
    """(Ré)indexe un document : après un échec (status failed), ou pour tout recalculer."""
    _check_id(document_id)
    row = db.get_document(document_id)
    if not row or not principal.can_read(row["category"]):
        raise HTTPException(404, "Document introuvable.")
    background.add_task(pipeline.index_document, document_id)
    return {"document_id": document_id, "message": "Indexation lancée : suivre le champ status avec GET /documents/{id}."}


@app.get("/documents")
def list_documents(request: Request, category: str | None = None, status: str | None = None,
                   principal: Principal = Depends(require_user)):
    if category and not principal.can_read(category):
        raise _api_error(_request_id(request), 403, "forbidden_category",
                         f"Votre rôle ne permet pas de lire la catégorie {category}.")
    return [row for row in db.list_documents(category, status) if principal.can_read(row["category"])]


@app.get("/documents/{document_id}")
def get_document(document_id: str, principal: Principal = Depends(require_user)):
    _check_id(document_id)
    row = db.get_document(document_id)
    if not row or not principal.can_read(row["category"]):
        raise HTTPException(404, "Document introuvable.")
    return row


@app.patch("/documents/{document_id}")
def update_document(document_id: str, body: DocumentUpdate, request: Request, background: BackgroundTasks,
                    principal: Principal = Depends(require_user)):
    _check_id(document_id)
    current = db.get_document(document_id)
    if not current or not principal.can_read(current["category"]):
        raise HTTPException(404, "Document introuvable.")
    fields = body.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(400, "Aucun champ à modifier.")
    if any(fields.get(k, "x") is None for k in NOT_NULLABLE):
        raise HTTPException(422, f"Ces champs ne peuvent pas être null : {sorted(NOT_NULLABLE)}.")
    new_category = fields.get("category")
    if new_category and not principal.can_read(new_category):
        raise _api_error(_request_id(request), 403, "forbidden_category",
                         f"Votre rôle ne permet pas de classer un document en {new_category}.")
    row = correct_document(document_id, fields)
    if not row:
        raise HTTPException(404, "Document introuvable.")
    background.add_task(pipeline.sync_after_update, document_id, fields)   # index cohérent avec PostgreSQL
    return row


@app.delete("/documents/{document_id}")
def delete_document(document_id: str, principal: Principal = Depends(require_user)):
    _check_id(document_id)
    current = db.get_document(document_id)
    if not current or not principal.can_read(current["category"]):
        raise HTTPException(404, "Document introuvable.")
    try:
        pipeline.remove_from_index(document_id)      # d'abord l'index : s'il échoue, rien n'est supprimé, on peut réessayer
    except Exception as exc:
        raise HTTPException(500, f"Suppression dans l'index impossible, document conservé : {exc}")
    try:
        row = remove_document(document_id)
    except Exception as exc:
        log.exception("Suppression PostgreSQL/fichier impossible pour %s", document_id)
        try:
            db.set_index_status(document_id, "failed",
                                error=f"Suppression impossible après retrait de l'index : "
                                      f"{type(exc).__name__}: {exc}"[:1000])
        except Exception:
            log.exception("Impossible de signaler l'échec de suppression pour %s", document_id)
        raise HTTPException(500, f"Document retiré de l'index mais suppression en base impossible : {exc}")
    if not row:
        raise HTTPException(404, "Document introuvable.")
    return {"deleted": document_id}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, response: Response, principal: Principal = Depends(require_user)):
    """Répond à une question. Authentification X-API-Key et ACL par catégorie (Phase 5A)."""
    request_id = str(uuid.uuid4())
    response.headers["X-Request-ID"] = request_id
    start = time.perf_counter()
    if body.category and not principal.can_read(body.category):
        log.info("ask forbidden_category request_id=%s user=%s category=%s",
                 request_id, principal.username, body.category)
        raise _api_error(request_id, 403, "forbidden_category",
                         f"Votre rôle ne permet pas d'interroger la catégorie {body.category}.")
    try:
        question = validate_question(body.question)
    except QuestionError as exc:
        log.info("ask rejected request_id=%s code=%s", request_id, exc.code)
        raise _api_error(request_id, 422, exc.code, str(exc))

    try:
        result = answer_with_agent(question, k=body.k, mode=body.mode, category=body.category,
                                   allowed_categories=principal.allowed_categories)
    except QuestionError as exc:
        log.info("ask rejected request_id=%s code=%s", request_id, exc.code)
        raise _api_error(request_id, 422, exc.code, str(exc))
    except EmbeddingTimeoutError as exc:
        log.warning("ask embedding_timeout request_id=%s", request_id)
        raise _api_error(request_id, 504, "embedding_timeout", str(exc))
    except EmbeddingError as exc:
        log.warning("ask embedding_error request_id=%s", request_id)
        raise _api_error(request_id, 503, "embedding_error", str(exc))
    except LLMTimeoutError as exc:
        log.warning("ask llm_timeout request_id=%s", request_id)
        raise _api_error(request_id, 504, "llm_timeout", str(exc))
    except LLMError as exc:
        log.warning("ask llm_error request_id=%s", request_id)
        raise _api_error(request_id, 503, "llm_error", str(exc))
    except IndexMismatchError as exc:
        log.warning("ask index_mismatch request_id=%s", request_id)
        raise _api_error(request_id, 503, "index_mismatch", str(exc))
    except Exception:
        log.exception("ask internal_error request_id=%s", request_id)
        raise _api_error(request_id, 500, "internal_error", "Erreur interne lors du traitement de la question.")

    sources = [SourceOut(
        n=source["n"], document_id=source.get("document_id"), title=source.get("title"),
        section=source.get("section"), page_start=source.get("page_start"), page_end=source.get("page_end"),
        source_type=source.get("source_type"), citation=source.get("citation"), score=source.get("score"),
        tool=source.get("tool"), excerpt=source.get("excerpt"),
    ) for source in result.get("sources", [])]
    warnings = result.get("warnings", [])
    duration = round(time.perf_counter() - start, 3)
    log.info("ask request_id=%s mode=%s k=%s category=%s refused=%s sources=%s warnings=%s duration_s=%.3f",
             request_id, body.mode, body.k, body.category, result.get("refused"), len(sources), len(warnings),
             duration)
    debug = None
    if body.debug:
        debug = AskDebug(raw=result.get("raw", ""), passages=result.get("passages", []),
                         plan=result.get("plan"), tool_results=result.get("tool_results", []))
    return AskResponse(
        request_id=request_id,
        answer=result["answer"],
        refused=result["refused"],
        sources=sources,
        warnings=warnings,
        model=result.get("model"),
        seconds=result.get("seconds", 0.0),
        prompt_tokens=result.get("prompt_tokens", 0),
        output_tokens=result.get("output_tokens", 0),
        tools_used=result.get("tools_used", []),
        verification=result.get("verification"),
        debug=debug,
    )


# --- Frontend : identité, conversations et messages (Phase frontend) ---

@app.get("/auth/me")
def auth_me(principal: Principal = Depends(require_user)):
    """Vérifie la clé API et renvoie l'utilisateur, son rôle et ses catégories autorisées."""
    return principal.as_dict()


def _conversation_or_404(conversation_id: str, principal: Principal) -> dict:
    if not UUID_RE.match(conversation_id):
        raise HTTPException(404, "Conversation introuvable.")
    row = conversations.get_conversation(conversation_id, principal.username)
    if not row:
        raise HTTPException(404, "Conversation introuvable.")
    return row


@app.get("/conversations")
def list_conversations(principal: Principal = Depends(require_user)):
    return conversations.list_conversations(principal.username)


@app.post("/conversations", status_code=201)
def create_conversation(body: ConversationCreate | None = None,
                        principal: Principal = Depends(require_user)):
    return conversations.create_conversation(principal.username, body.title if body else None)


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, principal: Principal = Depends(require_user)):
    row = _conversation_or_404(conversation_id, principal)
    return {**row, "messages": conversations.list_messages(conversation_id)}


@app.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: str, body: ConversationUpdate,
                        principal: Principal = Depends(require_user)):
    _conversation_or_404(conversation_id, principal)
    try:
        row = conversations.rename_conversation(conversation_id, principal.username, body.title)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if not row:
        raise HTTPException(404, "Conversation introuvable.")
    return row


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str, principal: Principal = Depends(require_user)):
    _conversation_or_404(conversation_id, principal)
    row = conversations.delete_conversation(conversation_id, principal.username)
    if not row:
        raise HTTPException(404, "Conversation introuvable.")
    return {"deleted": conversation_id}


@app.post("/conversations/{conversation_id}/messages", response_model=ChatResponse)
def send_message(conversation_id: str, body: ChatMessageRequest, response: Response,
                 principal: Principal = Depends(require_user)):
    """Ajoute un message et répond avec les droits de l'utilisateur.

    L'historique de la conversation est transmis comme contexte de suivi uniquement :
    les réponses précédentes ne sont pas considérées comme des preuves vérifiées.
    """
    _conversation_or_404(conversation_id, principal)
    request_id = str(uuid.uuid4())
    response.headers["X-Request-ID"] = request_id
    start = time.perf_counter()
    if body.category and not principal.can_read(body.category):
        raise _api_error(request_id, 403, "forbidden_category",
                         f"Votre rôle ne permet pas d'interroger la catégorie {body.category}.")
    try:
        question = validate_question(body.question)
    except QuestionError as exc:
        raise _api_error(request_id, 422, exc.code, str(exc))

    history = conversations.list_messages(conversation_id)
    try:
        result = answer_with_agent(question, k=body.k, mode=body.mode, category=body.category,
                                   allowed_categories=principal.allowed_categories,
                                   conversation_history=history)
    except QuestionError as exc:
        raise _api_error(request_id, 422, exc.code, str(exc))
    except EmbeddingTimeoutError as exc:
        raise _api_error(request_id, 504, "embedding_timeout", str(exc))
    except EmbeddingError as exc:
        raise _api_error(request_id, 503, "embedding_error", str(exc))
    except LLMTimeoutError as exc:
        raise _api_error(request_id, 504, "llm_timeout", str(exc))
    except LLMError as exc:
        raise _api_error(request_id, 503, "llm_error", str(exc))
    except IndexMismatchError as exc:
        raise _api_error(request_id, 503, "index_mismatch", str(exc))
    except Exception:
        log.exception("chat internal_error request_id=%s", request_id)
        raise _api_error(request_id, 500, "internal_error", "Erreur interne lors du traitement de la question.")

    try:
        user_message = conversations.add_message(conversation_id, "user", question, request_id=request_id)
        conversations.set_title_if_default(conversation_id, question)
        assistant_message = conversations.add_message(
            conversation_id, "assistant", result["answer"], request_id=request_id,
            sources=result.get("sources", []), warnings=result.get("warnings", []),
            refused=result.get("refused", False), model=result.get("model"),
            seconds=result.get("seconds"),
        )
    except Exception:
        log.exception("chat persistence_error request_id=%s", request_id)
        raise _api_error(request_id, 500, "storage_error", "Impossible d'enregistrer la conversation.")

    sources = [SourceOut(
        n=source["n"], document_id=source.get("document_id"), title=source.get("title"),
        section=source.get("section"), page_start=source.get("page_start"), page_end=source.get("page_end"),
        source_type=source.get("source_type"), citation=source.get("citation"), score=source.get("score"),
        tool=source.get("tool"), excerpt=source.get("excerpt"),
    ) for source in result.get("sources", [])]
    warnings = result.get("warnings", [])
    duration = round(time.perf_counter() - start, 3)
    log.info("chat request_id=%s conversation=%s user=%s refused=%s sources=%s warnings=%s duration_s=%.3f",
             request_id, conversation_id, principal.username, result.get("refused"), len(sources),
             len(warnings), duration)
    debug = None
    if body.debug:
        debug = AskDebug(raw=result.get("raw", ""), passages=result.get("passages", []),
                         plan=result.get("plan"), tool_results=result.get("tool_results", []))
    return ChatResponse(
        request_id=request_id,
        conversation_id=conversation_id,
        message_id=assistant_message["message_id"],
        user_message_id=user_message["message_id"],
        answer=result["answer"],
        refused=result["refused"],
        sources=sources,
        warnings=warnings,
        model=result.get("model"),
        seconds=result.get("seconds", 0.0),
        prompt_tokens=result.get("prompt_tokens", 0),
        output_tokens=result.get("output_tokens", 0),
        tools_used=result.get("tools_used", []),
        verification=result.get("verification"),
        debug=debug,
    )
