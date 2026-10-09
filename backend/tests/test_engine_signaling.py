"""Both signaling consumers enforce the same configured credential origin."""

import pytest

from control_plane.api.routers import calls, simulations
from control_plane.config import settings
from control_plane.db.models.simulation import AgentSimulation


@pytest.mark.parametrize("consumer", ["handoff", "simulation"])
@pytest.mark.parametrize("base,url,expected", [
    ("https://engine.example", "/signal?session=1", "wss://engine.example/signal?session=1"),
    ("https://engine.example/api", "/signal", "wss://engine.example/api/signal"),
    ("https://engine.example/api/", "signal", "wss://engine.example/api/signal"),
    # The credential boundary is the origin, not a path subtree. Preserve the
    # previous URL-join semantics, including dot resolution and encoded bytes.
    ("https://engine.example/api", "../signal", "wss://engine.example/signal"),
    ("https://engine.example/api", "..", "wss://engine.example/"),
    ("https://engine.example/api", "a/../../signal", "wss://engine.example/signal"),
    ("https://engine.example/api", "/../signal", "wss://engine.example/signal"),
    ("https://engine.example/api", "%2e%2e/signal", "wss://engine.example/api/%2e%2e/signal"),
    ("https://engine.example/api", "wss://engine.example/other", "wss://engine.example/other"),
    ("https://engine.example", "https://engine.example/signal", "wss://engine.example/signal"),
    ("https://engine.example", "wss://ENGINE.example:443/signal", "wss://engine.example/signal"),
    ("http://engine.example", "ws://engine.example:80/signal", "ws://engine.example/signal"),
    ("http://engine.example:8091", "http://engine.example:8091/signal", "ws://engine.example:8091/signal"),
    ("http://[::1]:8091", "ws://[::1]:8091/signal", "ws://[::1]:8091/signal"),
    (None, "wss://engine.example/signal", None),
    ("", "https://engine.example/signal", None),
    ("https://engine.example", "wss://foreign.example/signal", None),
    ("https://engine.example", "https://foreign.example/signal", None),
    ("https://engine.example", "wss://engine.example.foreign.example/signal", None),
    ("https://engine.example", "wss://engine.example:444/signal", None),
    ("https://engine.example", "ws://engine.example/signal", None),
    ("http://engine.example", "wss://engine.example/signal", None),
    ("https://engine.example", "wss://user:password@engine.example/signal", None),
    ("https://engine.example", "wss://engine.example@foreign.example/signal", None),
    ("https://engine.example", "wss://@engine.example/signal", None),
    ("https://engine.example", "//foreign.example/signal", None),
    ("https://engine.example", "//engine.example/signal", None),
    ("https://engine.example", "https:signal", None),
    ("https://engine.example", "ftp://engine.example/signal", None),
    ("https://engine.example", "wss://engine.example:invalid/signal", None),
    ("https://engine.example", "wss://engine.example:65536/signal", None),
    ("https://engine.example", "wss://engine.example:0/signal", None),
    ("https://engine.example", "wss://[invalid/signal", None),
    ("https://engine.example", " wss://engine.example/signal", None),
    ("https://engine.example", "wss://engine.\nexample/signal", None),
    ("https://engine.example", "/signal\x00", None),
    ("https://engine.example", "/signal\\other", None),
    ("https://engine.example", "/signal#fragment", None),
    ("https://engine.example", "wss://engine.example/signal#", None),
    ("https://user:password@engine.example", "/signal", None),
    ("https://engine.example:invalid", "/signal", None),
    ("https://engine.example:0", "/signal", None),
    ("https://engine.example?query=1", "/signal", None),
    ("https://engine.example#fragment", "/signal", None),
    ("https://engine.\nexample", "/signal", None),
    ("engine.example", "wss://engine.example/signal", None),
    ("ftp://engine.example", "wss://engine.example/signal", None),
])
def test_signaling_resolver_pins_engine_origin(
    monkeypatch: pytest.MonkeyPatch, consumer: str, base: str | None,
    url: str, expected: str | None,
) -> None:
    monkeypatch.setattr(settings, "call_engine_base_url", base)
    if consumer == "handoff":
        actual = calls._engine_signaling_ws_url(url)
    else:
        actual = simulations._simulation_voice_engine_ws_url(
            AgentSimulation(voice_signaling_url=url),
        )
    assert actual == expected


def test_simulation_fallback_path_stays_on_configured_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    assert simulations._simulation_voice_engine_ws_url(
        AgentSimulation(engine_simulation_id="engine_sim_1"),
    ) == "wss://engine.example/v1/simulations/engine_sim_1/voice/signaling"
