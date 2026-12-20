"""Recherche par MOTS (BM25) : complète la recherche par sens (dense).
Le dense retrouve les reformulations mais rate les identifiants exacts (CR-014-02, INC-2026-0412, TSK-003).
BM25 compte les mots communs entre la question et chaque segment, en donnant plus de poids aux mots rares.
Écrit sans dépendance externe (Python pur) : rien à installer."""
import math
import re
import unicodedata
from collections import Counter

# mots très fréquents sans valeur pour la recherche (anglais + français)
STOPWORDS = frozenset("""
the a an of to in on for and or is are was were be by with at as it its this that what which who whom how does do did
many much from if has have had can will would should there their then than into about per
le la les un une des du de et ou est sont etait que qui quoi quel quelle quels quelles combien ai je mon ma mes en dans
pour par sur au aux ce ces cette il elle ils elles nous vous avec
""".split())

_WORD = re.compile(r"[a-z0-9]+(?:[-_/.][a-z0-9]+)*")      # « cr-014-02 » reste un seul mot
_SPLIT = re.compile(r"[-_/.]")


def _keep(token: str) -> bool:
    """Ni mot vide, ni lettre isolée (reste d'une apostrophe : « l'étranger » -> « l »). Un chiffre seul est gardé."""
    return token not in STOPWORDS and not (len(token) == 1 and token.isalpha())


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents. Un identifiant composé donne le mot entier ET ses morceaux :
    « CR-014-02 » -> cr-014-02, cr, 014, 02 (une question qui n'écrit que « 014 » retrouve quand même le segment)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens: list[str] = []
    for word in _WORD.findall(text):
        parts = _SPLIT.split(word)
        if _keep(word):
            tokens.append(word)
        if len(parts) > 1:
            tokens += [p for p in parts if _keep(p)]
    return tokens


class Bm25Index:
    """BM25 « Okapi » classique (k1 = 1,5 ; b = 0,75) sur une liste de textes."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}       # mot -> [(n° du segment, occurrences)]
        self.lengths: list[int] = []
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            self.lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings.setdefault(term, []).append((i, tf))
        self.n = len(texts)
        self.avg_len = (sum(self.lengths) / self.n) if self.n else 0.0

    def search(self, query: str, k: int = 20, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        """[(n° du segment, score)] du meilleur au moins bon, uniquement les segments qui partagent un mot."""
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                if allowed is not None and i not in allowed:
                    continue
                norm = 1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1.0)
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
