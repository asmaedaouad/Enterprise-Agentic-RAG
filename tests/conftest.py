import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def authenticated_admin():
    """Les tests existants ne portent pas sur l'authentification : ils utilisent un admin fictif.

    tests/test_auth.py et tests/test_acl_retrieval.py retirent cette dérogation pour tester
    la vraie dépendance `require_user` et les refus 401/403.
    """
    from src import main
    from src.auth import Principal
    from src.auth.roles import CATEGORIES

    principal = Principal(username="test-admin", role="admin", allowed_categories=frozenset(CATEGORIES))
    previous = main.app.dependency_overrides.get(main.require_user)
    main.app.dependency_overrides[main.require_user] = lambda: principal
    yield principal
    if previous is None:
        main.app.dependency_overrides.pop(main.require_user, None)
    else:
        main.app.dependency_overrides[main.require_user] = previous
