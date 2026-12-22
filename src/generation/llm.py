"""Client du modèle de langage local (Ollama, route /api/chat). Aucun document ne quitte la machine.

Comme pour les embeddings : une interface commune (`LLM`) permet de brancher un faux modèle dans les tests."""
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from src.config import LLM_MAX_TOKENS, LLM_NUM_CTX, LLM_TIMEOUT, OLLAMA_LLM_MODEL, OLLAMA_URL


class LLMError(RuntimeError):
    """Erreur du modèle de langage, avec un message qui dit quoi faire."""


class LLMTimeoutError(LLMError):
    """Le modèle de langage n'a pas répondu dans le délai imparti."""


@dataclass
class LLMReply:
    text: str
    seconds: float
    prompt_tokens: int = 0       # tokens lus par le modèle (consignes + passages + question)
    output_tokens: int = 0       # tokens écrits par le modèle


class LLM(Protocol):
    model_name: str
    num_ctx: int

    def chat(self, messages: list[dict]) -> LLMReply: ...


class OllamaLLM:
    """temperature 0 : à question égale, réponse (presque) égale. C'est nécessaire pour comparer deux modèles."""

    def __init__(self, model_name: str = OLLAMA_LLM_MODEL, base_url: str = OLLAMA_URL, num_ctx: int = LLM_NUM_CTX,
                 max_tokens: int = LLM_MAX_TOKENS, timeout: float = LLM_TIMEOUT, keep_alive: str = "10m"):
        self.model_name, self.base_url = model_name, base_url.rstrip("/")
        self.num_ctx, self.max_tokens, self.timeout, self.keep_alive = num_ctx, max_tokens, timeout, keep_alive

    def chat(self, messages: list[dict]) -> LLMReply:
        payload = {"model": self.model_name, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
                   "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_tokens}}
        start = time.perf_counter()
        try:
            response = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except httpx.ConnectError as exc:
            raise LLMError("Ollama ne répond pas : lance l'application Ollama (ou « ollama serve »).") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Le modèle n'a pas répondu en {self.timeout:.0f} s (PC trop chargé ?). Ferme des "
                                  "applications, ou augmente LLM_TIMEOUT dans .env.") from exc
        if response.status_code == 404:
            raise LLMError(f"Modèle « {self.model_name} » introuvable : lance  ollama pull {self.model_name}")
        if response.status_code >= 400:
            raise LLMError(f"Ollama a répondu {response.status_code} : {response.text[:200]}")
        data = response.json()
        text = (data.get("message") or {}).get("content", "")
        return LLMReply(text=text.strip(), seconds=round(time.perf_counter() - start, 1),
                        prompt_tokens=int(data.get("prompt_eval_count") or 0),
                        output_tokens=int(data.get("eval_count") or 0))


_default: LLM | None = None


def get_llm() -> LLM:
    """Modèle choisi par OLLAMA_LLM_MODEL, créé une seule fois."""
    global _default
    if _default is None:
        _default = OllamaLLM()
    return _default
