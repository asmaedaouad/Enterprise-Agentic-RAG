"""Porte de qualité locale : lance toute la suite de tests avec l'interpréteur courant.

Usage : python -m scripts.quality_gate [options pytest...]
Aucun appel réseau, aucun envoi vers un service distant.
"""
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    extra = list(sys.argv[1:] if argv is None else argv)
    command = [sys.executable, "-m", "pytest", "tests", "-q", *extra]
    print("Commande :", " ".join(command))
    completed = subprocess.run(command, cwd=BASE_DIR)
    if completed.returncode == 0:
        print("\nQualité : OK")
    else:
        print(f"\nQualité : ECHEC (code {completed.returncode})")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
