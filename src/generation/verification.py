"""Phase 5B : vérification déterministe des citations et du soutien des faits.

Aucun modèle de langage n'intervient ici : on compare le texte de la réponse aux
contextes réellement cités (passages PDF et/ou blocs d'outil Excel).

Contrôles :
- citations : les numéros cités doivent exister (déjà vérifié par generator.py) ;
- nombres : chaque nombre de la réponse doit apparaître dans les contextes cités
  (les écritures 561,500 / 561 500 / 561500 sont équivalentes ; un arrondi comme
  11.6 pour 11.634 est accepté) ;
- entités : identifiants (TSK-014, INC-2026-0412, IA-03...) et noms propres
  (Client Portal Renewal, Ravi Patel...) doivent apparaître dans les contextes cités.

La vérification est volontairement conservatrice : elle est ignorée si la réponse
est un refus, si aucune citation valide n'existe, si une citation est invalide ou
si un contexte d'outil a été tronqué (on ne peut alors pas conclure).
"""
import re
import unicodedata

CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_NUMBER_RE = re.compile(r"\d+(?::\d{2}(?::\d{2})?|[.,]\d+)*")
_IDENTIFIER_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)+\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")
_WORD_RE = re.compile(r"\b[A-ZÀ-Ý][A-Za-zÀ-ÿ'’]{2,}\b")
_SENTENCE_END = ".!?:;\n"

# Mots courants en début de phrase ou de liste : jamais considérés comme des entités.
_COMMON_CAPITALIZED = frozenset("""
the this these those that it its he she they we you i a an in on at for from to by with and or but
if no not yes however therefore according based total top note answer question summary overview
both each all some one two three also only please contact use see below above here there their his
her our your my me him them us do does did can could should would may might must will shall have
has had is are was were be been being as of per about into than then so such when where which who
whom whose what why how
""".split())
_MONTHS_DAYS = frozenset("""
january february march april may june july august september october november december
janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre
monday tuesday wednesday thursday friday saturday sunday
lundi mardi mercredi jeudi vendredi samedi dimanche
""".split())
_GENERIC_ACRONYMS = frozenset({"PDF", "XLSX", "DOCX", "CSV", "LLM", "RAG", "API", "OCR", "URL",
                              "EUR", "USD", "GBP", "MAD", "CHF"})


def strip_citations(text: str) -> str:
    """Retire les marqueurs [1], [2, 4] pour ne pas analyser les numéros de citation comme des faits."""
    return CITATION_RE.sub(" ", text or "")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    return " ".join(text.split())


def _fold(text: str) -> str:
    return _normalize(text).casefold()


def canonical_number(token: str) -> str:
    """Écriture comparable d'un nombre : 561,500 = 561 500 = 561500 ; 09:05 = 9:05 ; 4.30 = 4.3."""
    token = token.strip()
    if ":" in token:                                   # heure : composants numériques
        return ":".join(str(int(part)) for part in token.split(":"))
    token = re.sub(r"[\s\u202f\u00a0]", "", token)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):      # virgule = séparateur de milliers (561,500)
        token = token.replace(",", "")
    elif "." in token:                                  # point = séparateur décimal (11.634, 4.3)
        whole, _, frac = token.partition(".")
        whole = str(int(whole or "0"))
        frac = frac.rstrip("0")
        return f"{whole}.{frac}" if frac else whole
    else:
        token = token.replace(",", ".")                # virgule décimale à la française (4,3)
    if "." in token:
        whole, _, frac = token.partition(".")
        whole = str(int(whole or "0"))
        frac = frac.rstrip("0")
        return f"{whole}.{frac}" if frac else whole
    return str(int(token or "0"))


def extract_numbers(text: str) -> list[str]:
    """Nombres d'un texte, dans l'ordre d'apparition, sans doublons (citations retirées)."""
    cleaned = strip_citations(text)
    cleaned = re.sub(r"(?<=\d)[\s\u202f\u00a0](?=\d{3}\b)", "", cleaned)
    found: list[str] = []
    for token in _NUMBER_RE.findall(cleaned):
        value = canonical_number(token)
        if value not in found:
            found.append(value)
    return found


def _number_supported(answer_number: str, context_numbers: set[str]) -> bool:
    if answer_number in context_numbers:
        return True
    # Arrondi d'affichage accepté uniquement pour un nombre décimal (11.6 pour 11.634 ; 6.9 pour 6.875).
    if "." not in answer_number or ":" in answer_number:
        return False
    try:
        target = float(answer_number)
    except ValueError:
        return False
    decimals = len(answer_number.split(".")[1])
    for candidate in context_numbers:
        if "." not in candidate or ":" in candidate:
            continue
        try:
            value = float(candidate)
        except ValueError:
            continue
        if abs(round(value, decimals) - target) <= 1e-9:
            return True
    return False


def extract_entities(text: str) -> list[str]:
    """Identifiants et noms propres d'un texte (citations retirées), sans doublons."""
    cleaned = strip_citations(text)
    entities: list[str] = []

    def add(value: str) -> None:
        value = _normalize(value).strip(" .,;:'’\"()-")
        if not value or value.casefold() in _COMMON_CAPITALIZED or value.casefold() in _MONTHS_DAYS:
            return
        if value.upper() in _GENERIC_ACRONYMS:
            return
        for existing in entities:
            if _fold(existing) == _fold(value):
                return
        entities.append(value)

    for match in _IDENTIFIER_RE.finditer(cleaned):
        add(match.group(0))
    cleaned = _IDENTIFIER_RE.sub(" ", cleaned)

    for match in _ACRONYM_RE.finditer(cleaned):
        token = match.group(0)
        if token not in _GENERIC_ACRONYMS:
            add(token)

    # Noms propres : mots capitalisés consécutifs. Un mot seul en début de phrase est ignoré
    # (il s'agit presque toujours du premier mot de la phrase : "The", "He", "Total"...).
    matches = list(_WORD_RE.finditer(cleaned))
    index = 0
    while index < len(matches):
        start = matches[index].start()
        end = matches[index].end()
        group = [matches[index].group(0)]
        next_index = index + 1
        while next_index < len(matches):
            between = cleaned[end:matches[next_index].start()]
            if between == " ":
                group.append(matches[next_index].group(0))
                end = matches[next_index].end()
                next_index += 1
            else:
                break
        before = cleaned[:start].rstrip()
        at_sentence_start = not before or before[-1] in _SENTENCE_END
        kept = [word for word in group if word.casefold() not in _COMMON_CAPITALIZED
                and word.casefold() not in _MONTHS_DAYS]
        if kept and not (at_sentence_start and len(kept) == 1):
            add(" ".join(kept))
        index = next_index
    return entities


def _entity_supported(entity: str, context_folded: str) -> bool:
    target = _fold(entity)
    if not target:
        return True
    if target in context_folded:
        return True
    # Un nom composé de plusieurs mots est accepté si chacun de ses mots est présent
    # (ordre différent : "Patel Ravi" reste vérifiable).
    words = [word for word in re.findall(r"[a-z0-9à-ÿ._-]+", target) if len(word) >= 3]
    return len(words) > 1 and all(word in context_folded for word in words)


def empty_verification(reason: str) -> dict:
    return {
        "checked": False, "reason": reason, "cited": [],
        "numbers_checked": [], "unsupported_numbers": [],
        "entities_checked": [], "unsupported_entities": [],
    }


def verify_grounding(answer: str, passages: list[dict], tool_contexts: list[dict],
                     cited_numbers: list[int], invalid_numbers: list[int] | None = None,
                     truncated_context: bool = False) -> tuple[list[str], dict]:
    """Vérifie les nombres et entités de la réponse contre les contextes cités.

    Renvoie (avertissements ajoutés, détails de vérification). Les avertissements possibles
    sont `unsupported_number` et `unsupported_entity`. Aucun avertissement n'est ajouté
    quand la vérification ne peut pas conclure (refus, citation absente/invalide, troncature).
    """
    invalid_numbers = list(invalid_numbers or [])
    if invalid_numbers:
        return [], empty_verification("invalid_citation")
    if not cited_numbers:
        return [], empty_verification("no_valid_citation")
    if truncated_context:
        return [], empty_verification("truncated_context")

    pieces: list[str] = []
    cited_contexts: list[int] = []
    for number in cited_numbers:
        if 1 <= number <= len(passages):
            pieces.append(str(passages[number - 1].get("text") or ""))
            cited_contexts.append(number)
        else:
            index = number - len(passages) - 1
            if 0 <= index < len(tool_contexts):
                context = tool_contexts[index]
                pieces.append(str(context.get("text") or "") + " " + str(context.get("citation") or ""))
                cited_contexts.append(number)
    if not pieces:
        return [], empty_verification("no_valid_citation")

    context = "\n".join(pieces)
    context_numbers = set(extract_numbers(context))
    context_folded = _fold(context)

    numbers_checked = extract_numbers(answer)
    unsupported_numbers = [number for number in numbers_checked
                           if not _number_supported(number, context_numbers)]
    entities_checked = extract_entities(answer)
    unsupported_entities = [entity for entity in entities_checked
                            if not _entity_supported(entity, context_folded)]

    warnings: list[str] = []
    if unsupported_numbers:
        warnings.append("unsupported_number")
    if unsupported_entities:
        warnings.append("unsupported_entity")
    details = {
        "checked": True, "reason": "ok", "cited": cited_contexts,
        "numbers_checked": numbers_checked, "unsupported_numbers": unsupported_numbers,
        "entities_checked": entities_checked, "unsupported_entities": unsupported_entities,
    }
    return warnings, details
