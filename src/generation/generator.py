"""Partie online, étape 2 : question -> passages (retrieval) -> modèle de langage -> réponse avec sources.

answer_question() renvoie toujours un dictionnaire :
  answer     le texte à montrer à la personne (réponse, ou message « je n'ai pas trouvé »)
  refused    True si le modèle a dit que les passages ne contiennent pas la réponse
  sources    les passages réellement cités : [{n, citation, document_id, score, title, section, page_start,
             page_end, source_type}]
  warnings   problèmes détectés : "no_citation" (réponse sans source), "invalid_citation" (numéro inexistant),
             "context_full" (la fenêtre du modèle est pleine : des passages ont peut-être été coupés)
  + raw (texte brut du modèle), passages, model, seconds, prompt_tokens, output_tokens."""
import re

from src.generation.llm import LLM, get_llm
from src.generation.prompt import NOT_FOUND, build_agent_messages, build_messages
from src.generation.verification import empty_verification, verify_grounding
from src.retrieval.retriever import DEFAULT_K, DEFAULT_MODE, retrieve

MSG_NOT_FOUND = {"fr": "Je n'ai pas trouvé cette information dans les documents de l'entreprise.",
                 "en": "I could not find this information in the company documents."}

_FR_WORDS = frozenset("le la les un une des du de est sont quel quelle quels quelles combien comment pourquoi qui quand "
                      "ai je mon ma mes dans pour avec sur jours congés entreprise".split())
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
# formules qu'un modèle écrit parfois à la place de NOT_FOUND : sert à MESURER (eval), jamais à décider
_SOFT_REFUSAL = re.compile(r"(do(?:es)? not (?:contain|mention|provide|specify|say|include)|no information|not (?:mentioned|"
                           r"specified|provided|found in)|cannot (?:be )?(?:find|determine)|ne (?:contiennent?|mentionnent?|précisent?|"
                           r"donnent?) pas|pas d'information|aucune information|n'est pas (?:mentionn|précis|indiqu))", re.I)


def detect_language(question: str) -> str:
    """« fr » ou « en » : sert seulement à choisir la langue du message « je n'ai pas trouvé »."""
    if re.search(r"[éèêàùçôîâ]", question.lower()):
        return "fr"
    return "fr" if set(re.findall(r"[a-zà-ÿ']+", question.lower())) & _FR_WORDS else "en"


def is_refusal(text: str) -> bool:
    """Vrai si le modèle a écrit NOT_FOUND seul (ou presque : ponctuation, une courte phrase autour)."""
    t = text.strip()
    return bool(t) and NOT_FOUND.lower() in t.lower() and (t.lower().startswith(NOT_FOUND.lower()) or len(t) < 120)


def looks_like_soft_refusal(text: str) -> bool:
    return bool(_SOFT_REFUSAL.search(text))


def parse_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Numéros cités dans le texte -> (valides, invalides), sans doublons, dans l'ordre d'apparition."""
    valid: list[int] = []
    invalid: list[int] = []
    for group in _CITATION.findall(text):
        for number in re.findall(r"\d+", group):
            n = int(number)
            target = valid if 1 <= n <= n_passages else invalid
            if n not in target:
                target.append(n)
    return valid, invalid


def _excerpt(text: str | None, limit: int = 400) -> str:
    value = " ".join(str(text or "").split())
    return value[:limit].rstrip() + ("…" if len(value) > limit else "")


def generate_answer(question: str, passages: list[dict], tool_contexts: list[dict] | None = None,
                    llm: LLM | None = None, conversation_history: list[dict] | None = None) -> dict:
    """Rédige une réponse à partir de passages RAG et/ou de faits d'outils structurés numérotés.

    Les contextes d'outil viennent après les passages dans la numérotation des citations.
    Sans passages ni outil, refuse sans appeler le modèle (comportement de l'index vide).
    """
    question = (question or "").strip()
    passages = list(passages)
    tool_contexts = list(tool_contexts or [])
    base = {"question": question, "passages": passages, "n_passages": len(passages),
            "tool_contexts": tool_contexts, "warnings": [], "sources": [],
            "verification": empty_verification("no_context")}
    n_contexts = len(passages) + len(tool_contexts)
    if n_contexts == 0:                                  # index vide : inutile (et lent) d'appeler le modèle
        return {**base, "answer": MSG_NOT_FOUND[detect_language(question)], "refused": True, "raw": "", "model": None,
                "seconds": 0.0, "prompt_tokens": 0, "output_tokens": 0}

    llm = llm or get_llm()
    messages = (build_agent_messages(question, passages, tool_contexts, conversation_history=conversation_history)
                if tool_contexts else build_messages(question, passages, conversation_history=conversation_history))
    reply = llm.chat(messages)
    result = {**base, "raw": reply.text, "model": llm.model_name, "seconds": reply.seconds,
              "prompt_tokens": reply.prompt_tokens, "output_tokens": reply.output_tokens}
    if reply.prompt_tokens and reply.prompt_tokens >= llm.num_ctx - 16:
        result["warnings"].append("context_full")

    if is_refusal(reply.text):
        return {**result, "answer": MSG_NOT_FOUND[detect_language(question)], "refused": True,
                "verification": empty_verification("refused")}

    text = reply.text.replace(NOT_FOUND, "").strip()      # NOT_FOUND collé à une vraie réponse : on le retire
    valid, invalid = parse_citations(text, n_contexts)
    if invalid:
        result["warnings"].append("invalid_citation")
    if not valid:
        result["warnings"].append("no_citation")
    sources = []
    for n in valid:
        if n <= len(passages):
            passage = passages[n - 1]
            sources.append({"n": n, "citation": passage.get("citation"), "document_id": passage.get("document_id"),
                            "score": passage.get("score"), "title": passage.get("title"),
                            "section": passage.get("section"), "page_start": passage.get("page_start"),
                            "page_end": passage.get("page_end"), "source_type": passage.get("source_type"),
                            "excerpt": _excerpt(passage.get("text"))})
        else:
            context = tool_contexts[n - len(passages) - 1]
            sources.append({"n": n, "citation": context.get("citation"), "document_id": context.get("document_id"),
                            "score": None, "title": context.get("title"), "section": context.get("section"),
                            "page_start": None, "page_end": None,
                            "source_type": context.get("source_type", "xlsx_tool"), "tool": context.get("tool"),
                            "excerpt": _excerpt(context.get("text"))})
    if tool_contexts and not any(n > len(passages) for n in valid):
        result["warnings"].append("tool_not_cited")
    # Phase 5B : vérification déterministe des nombres et entités contre les contextes cités.
    truncated_context = any(context.get("truncated") for context in tool_contexts)
    verification_warnings, verification = verify_grounding(
        text, passages, tool_contexts, valid, invalid, truncated_context)
    for code in verification_warnings:
        if code not in result["warnings"]:
            result["warnings"].append(code)
    return {**result, "answer": text, "refused": False, "sources": sources, "verification": verification}


def answer_question(question: str, k: int = DEFAULT_K, mode: str = DEFAULT_MODE, category: str | None = None,
                    llm: LLM | None = None, store=None, embedder=None,
                    conversation_history: list[dict] | None = None) -> dict:
    question = (question or "").strip()
    passages = retrieve(question, k=k, category=category, mode=mode, store=store, embedder=embedder)
    return generate_answer(question, passages, llm=llm, conversation_history=conversation_history)
