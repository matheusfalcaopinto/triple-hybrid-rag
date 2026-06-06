"""Runtime bootstrap for dashboard backend.

Configures ``sys.path`` and loads the project ``.env`` so that subsequent
imports in :mod:`dashboard.backend.main` resolve cleanly. Importing this
module performs the side effects; do not import the symbols it uses.
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

try:
    from dotenv import load_dotenv

    load_dotenv(_PROJECT_ROOT / ".env", override=True)
except ImportError:
    pass
