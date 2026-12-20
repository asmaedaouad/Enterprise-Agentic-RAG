"""Partie online, étape 0 : vérifier la question AVANT de la vectoriser (embedding) et avant d'appeler le modèle.

Pourquoi avant : vectoriser une question, puis lire 8 passages, coûte plusieurs secondes à plusieurs minutes sur CPU.
Une question vide, absurde ou démesurée ne mérite aucun de ces calculs, et la personne doit savoir tout de suite quoi corriger.

Les contrôles sont volontairement simples et déterministes (pas de modèle de langage) :
  1. nettoyage      : caractères de contrôle et invisibles retirés, espaces normalisés ;
  2. vide           : rien après nettoyage ;
  3. trop courte    : moins de 3 caractères ;
  4. trop longue    : plus de QUESTION_MAX_CHARS caractères (1000 par défaut, réglable dans .env) ;
  5. sans contenu   : moins de 2 lettres (« ??? », « 12345 ») ;
  6. trop vague     : uniquement des mots vides ou des pronoms (« et pour lui ? », « pourquoi », « bonjour »).
Limite connue : une question grammaticalement complète mais ambiguë (« combien de jours ? » sans contexte) passe ce contrôle.
La détecter demande de comprendre le sens : ce sera le rôle de l'agent."""
import os
import re
import unicodedata

from src.retrieval.bm25 import STOPWORDS, tokenize

MAX_QUESTION_CHARS = int(os.getenv("QUESTION_MAX_CHARS") or 1000)
MIN_QUESTION_CHARS = 3
MIN_LETTERS = 2

# mots qui ne désignent aucun sujet : s'il ne reste rien d'autre, on ne sait pas quoi chercher
_VAGUE = frozenset("""
lui leur leurs eux cela ceci ca celui celle pourquoi comment quand ou alors aussi encore oui non ok merci bonjour salut bonsoir
this that these those it him her them they why when where yes no thanks thank hello hi hey please
""".split())

_MESSAGES = {      # code -> (français, anglais)
    "empty": ("La question est vide. Écris ta question.", "The question is empty. Please type your question."),
    "too_short": ("La question est trop courte : écris une phrase complète.",
                  "The question is too short: please write a full sentence."),
    "too_long": ("La question est trop longue (maximum {max} caractères, ici {n}). Raccourcis-la.",
                 "The question is too long (maximum {max} characters, here {n}). Please shorten it."),
    "no_content": ("La question ne contient pas de mots. Reformule-la avec des mots.",
                   "The question contains no words. Please rephrase it."),
    "too_vague": ("La question est trop vague : précise le sujet (qui, quoi, quel document ou quel projet).",
                  "The question is too vague: please say what it is about (who, what, which document or project)."),
}


class QuestionError(ValueError):
    """Question refusée. `code` dit pourquoi ; str(erreur) est le message en français, `.english` celui en anglais."""

    def __init__(self, code: str, **values):
        fr, en = _MESSAGES[code]
        super().__init__(fr.format(**values))
        self.code = code
        self.english = en.format(**values)


def clean_question(question: str | None) -> str:
    """Texte nettoyé : Unicode normalisé, caractères de contrôle et invisibles remplacés par une espace, espaces réduites."""
    text = unicodedata.normalize("NFC", question or "")
    text = "".join(" " if unicodedata.category(c) in ("Cc", "Cf") else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def validate_question(question: str | None) -> str:
    """Renvoie la question nettoyée, ou lève QuestionError."""
    text = clean_question(question)
    if not text:
        raise QuestionError("empty")
    if len(text) > MAX_QUESTION_CHARS:
        raise QuestionError("too_long", max=MAX_QUESTION_CHARS, n=len(text))
    if len(text) < MIN_QUESTION_CHARS:
        raise QuestionError("too_short")
    if sum(c.isalpha() for c in text) < MIN_LETTERS:
        raise QuestionError("no_content")
    if not [t for t in tokenize(text) if t not in _VAGUE and t not in STOPWORDS]:
        raise QuestionError("too_vague")
    return text
