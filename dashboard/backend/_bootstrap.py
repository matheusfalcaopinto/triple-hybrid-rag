"""Dashboard import paths and scoped legacy environment settings.

RAGConfig owns model and application settings. Dashboard-only legacy settings
may also come from the project .env, without exporting them into other callers.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent.parent
for _path in (_PROJECT_ROOT, _PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@lru_cache(maxsize=1)
def _project_environment_values() -> dict[str, str | None]:
    try:
        from dotenv import dotenv_values
    except ImportError:
        return {}
    return dict(dotenv_values(_PROJECT_ROOT / ".env"))


def dashboard_environment_value(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is not None:
        return value
    value = _project_environment_values().get(name)
    return value if value is not None else default
