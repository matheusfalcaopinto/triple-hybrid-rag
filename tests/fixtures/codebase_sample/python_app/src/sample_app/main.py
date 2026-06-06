"""Application entry point for code graph fixtures."""

import json

from sample_app import math_utils


def run() -> str:
    """Return a serialized computation result."""
    return json.dumps({"total": math_utils.add(1, 2)})
