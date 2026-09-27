"""Private call-suite scope contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CallTestScope:
    """Immutable identity for one authorized call-suite execution session."""

    run_dir: Path
    run_id: str
    chain_id: str
    binding_id: str
    call_sid: str
    contact_id: str
    contact_phone: str

