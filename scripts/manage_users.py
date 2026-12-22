"""Gestion locale des utilisateurs et clés API (Phase 5A).

Exemples :
    python -m scripts.manage_users create alice --role hr
    python -m scripts.manage_users create bob --role finance --categories Finance,Projects,General
    python -m scripts.manage_users list
    python -m scripts.manage_users disable alice
    python -m scripts.manage_users enable alice
    python -m scripts.manage_users rotate alice
    python -m scripts.manage_users delete alice

La clé générée n'est affichée qu'à la création ou à la rotation : seul son haché est
conservé dans PostgreSQL. `list` ne montre jamais de clé ni de haché.
"""
import argparse
import sys

from src.auth import ROLES
from src.auth.users import create_user, delete_user, list_users, rotate_key, set_active
from src.document_management import db


def _show_key(username: str, raw_key: str) -> None:
    print(f"Clé API de {username} (affichée une seule fois, à conserver côté client) :")
    print(raw_key)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="crée un utilisateur et génère sa clé API")
    create.add_argument("username")
    create.add_argument("--role", required=True, choices=ROLES)
    create.add_argument("--categories", help="catégories séparées par des virgules (défaut : celles du rôle)")

    sub.add_parser("list", help="liste les utilisateurs (sans clé)")

    for name in ("disable", "enable", "rotate", "delete"):
        command = sub.add_parser(name)
        command.add_argument("username")

    args = parser.parse_args(argv)
    try:
        db.init_db()
        if args.command == "create":
            row, raw_key = create_user(args.username, args.role, args.categories)
            print(f"Utilisateur créé : {row['username']} | rôle {row['role']} | "
                  f"catégories {', '.join(row['allowed_categories'])}")
            _show_key(row["username"], raw_key)
            return 0

        if args.command == "list":
            rows = list_users()
            if not rows:
                print("Aucun utilisateur.")
                return 0
            print("username | role | categories | actif")
            for row in rows:
                print(f"{row['username']} | {row['role']} | {','.join(row['allowed_categories'])} | "
                      f"{'oui' if row['active'] else 'non'}")
            return 0

        if args.command in ("disable", "enable"):
            row = set_active(args.username, args.command == "enable")
            if row is None:
                print(f"Utilisateur introuvable : {args.username}")
                return 1
            print(f"{row['username']} : {'actif' if row['active'] else 'désactivé'}")
            return 0

        if args.command == "rotate":
            row, raw_key = rotate_key(args.username)
            print(f"Nouvelle clé pour {row['username']} ; l'ancienne est révoquée.")
            _show_key(row["username"], raw_key)
            return 0

        if args.command == "delete":
            row = delete_user(args.username)
            if row is None:
                print(f"Utilisateur introuvable : {args.username}")
                return 1
            print(f"Utilisateur supprimé : {row['username']}")
            return 0
    except Exception as exc:
        print(f"Erreur : {type(exc).__name__}: {exc}")
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
