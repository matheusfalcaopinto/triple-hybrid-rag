"""Services package; importing one adapter must not load unrelated providers."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from voice_agent.services.evolution_client import EvolutionClient

__all__ = ["EvolutionClient"]


def __getattr__(name: str) -> Any:
    if name == "EvolutionClient":
        from voice_agent.services.evolution_client import EvolutionClient

        return EvolutionClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
