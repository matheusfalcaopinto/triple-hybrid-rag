"""Read the bundled Hermes-compatible operating skill without a checkout."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path


def read_agent_skill() -> str:
    """Return the same skill from an installed wheel or the source checkout."""
    bundled = files("triple_hybrid_rag").joinpath("skills", "triple-hybrid-rag", "SKILL.md")
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8")
    checkout = Path(__file__).resolve().parents[2] / "skills" / "triple-hybrid-rag" / "SKILL.md"
    if checkout.is_file():
        return checkout.read_text(encoding="utf-8")
    raise FileNotFoundError("The installed Triple-Hybrid RAG agent skill is missing")


def export_agent_skill(destination: str | Path) -> Path:
    """Write an explicitly selected skill file without replacing existing content."""
    content = read_agent_skill()
    path = Path(destination)
    with path.open("x", encoding="utf-8") as output:
        output.write(content)
    return path
