"""Garde-fous de reproductibilité : dépendances épinglées et configuration documentée."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_toutes_les_variables_de_config_sont_documentees_dans_env_example():
    config = (ROOT / "src" / "config.py").read_text(encoding="utf-8")
    used = set(re.findall(r'os\.getenv\(\s*["\']([A-Z][A-Z0-9_]*)["\']', config))
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"(?m)^(?:#\s*)?([A-Z][A-Z0-9_]*)=", example))
    assert used
    assert used <= documented, f"Variables absentes de .env.example : {sorted(used - documented)}"


def test_requirements_sont_epinglees():
    lines = [line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.strip().startswith("#")]
    assert lines
    pattern = re.compile(r"^[A-Za-z0-9_.-]+(?:\[[^\]]+\])?==[^\s=]+$")
    unpinned = [line for line in lines if not pattern.match(line)]
    assert not unpinned, f"Dépendances non épinglées : {unpinned}"
