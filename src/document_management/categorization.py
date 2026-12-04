"""Étape 6 : classification = préfixe du nom -> analyse du contenu -> General.
Une correction manuelle reste possible (PATCH /documents/{id})."""
import re
from dataclasses import dataclass

CATEGORIES = {
    "HR": "HR",
    "IT": "IT",
    "FIN": "Finance",
    "PROJ": "Projects",
    "GEN": "General",
}
CATEGORY_NAMES = ["HR", "IT", "Finance", "Projects", "General"]

DEPARTMENTS = {
    "HR": "Human Resources",
    "IT": "Information Technology",
    "Finance": "Finance",
    "Projects": "Project Management",
    "General": "General",
}

# 01_Company_Profile.pdf ou HR_Leave_Policy.pdf : le préfixe numérique optionnel est ignoré
_PREFIX = re.compile(r"^(?:\d+[_\-])?(HR|IT|FIN|PROJ|GEN)[_\-]", re.IGNORECASE)

KEYWORDS = {
    "HR": ["hr", "leave", "vacation", "handbook", "employee", "recruitment", "onboarding",
           "remote work", "benefits", "payroll", "disciplinary", "human resources"],
    "IT": ["information technology", "security", "password", "incident", "phishing", "backup",
           "access control", "vpn", "network", "firewall", "mfa"],
    "Finance": ["finance", "expense", "invoice", "budget", "reimbursement", "purchase",
                "travel", "accounting", "procurement"],
    "Projects": ["project", "kickoff", "milestone", "sprint", "risk", "change request",
                 "deliverable", "stakeholder", "status report"],
}

SUBCATEGORY_RULES = {
    "HR": [("handbook", "Employee Policies"), ("policy", "Employee Policies"),
           ("procedure", "HR Procedures"), ("leave", "Leave"), ("recruit", "Recruitment")],
    "IT": [("incident", "Incident Management"), ("security", "Security"),
           ("access", "Access Management"), ("backup", "Backup")],
    "Finance": [("expense", "Expenses"), ("purchase", "Procurement"),
                ("budget", "Budgeting"), ("invoice", "Invoicing")],
    "Projects": [("kickoff", "Project Meetings"), ("review", "Project Meetings"),
                 ("meeting", "Project Meetings"), ("guide", "Project Management"),
                 ("management", "Project Management")],
    "General": [("company", "Company Information"), ("profile", "Company Information"),
                ("announcement", "Announcements")],
}

FILENAME_WEIGHT = 3      # un mot dans le nom/titre pèse plus qu'un mot dans le texte
MIN_SCORE = 3            # en dessous : pas assez clair -> General
MIN_RATIO = 2            # le meilleur score doit valoir au moins 2x le deuxième, sinon -> General


@dataclass
class Classification:
    category: str
    category_source: str     # filename_prefix | content | default
    department: str
    subcategory: str | None


def category_from_filename(filename: str) -> str | None:
    match = _PREFIX.match(filename)
    return CATEGORIES[match.group(1).upper()] if match else None


def _count(keyword: str, text: str) -> int:
    return len(re.findall(rf"\b{re.escape(keyword)}\b", text))


def category_from_text(name: str, text: str) -> str | None:
    name = re.sub(r"[_\-.:]+", " ", name.lower())
    text = text.lower()
    scores = {}
    for category, words in KEYWORDS.items():
        score = 0
        for w in words:
            score += FILENAME_WEIGHT * min(_count(w, name), 1)
            score += min(_count(w, text), 5)   # plafonné : un mot répété ne domine pas
        scores[category] = score
    best = max(scores, key=scores.get)
    ranked = sorted(scores.values(), reverse=True)
    if ranked[0] < MIN_SCORE or ranked[0] < MIN_RATIO * ranked[1]:   # trop faible ou multi-sujets
        return None
    return best


def detect_subcategory(category: str, name: str) -> str | None:
    name = re.sub(r"[_\-.:]+", " ", name.lower())
    for keyword, subcategory in SUBCATEGORY_RULES.get(category, []):
        if re.search(rf"\b{keyword}", name):
            return subcategory
    return None


def classify(filename: str, title: str, text: str) -> Classification:
    by_prefix = category_from_filename(filename)
    if by_prefix:
        category, source = by_prefix, "filename_prefix"
    elif by_text := category_from_text(f"{filename} {title}", text):
        category, source = by_text, "content"
    else:
        category, source = "General", "default"
    return Classification(category, source, DEPARTMENTS[category],
                          detect_subcategory(category, f"{filename} {title}"))
