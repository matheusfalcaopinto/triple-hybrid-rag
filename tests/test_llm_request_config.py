"""The terminal and voice pipeline must send the same provider controls."""

import pytest


@pytest.mark.parametrize("enabled", [False, True])
def test_deepseek_request_controls(enabled: bool) -> None:
    from voice_agent.llm_config import completion_options

    assert completion_options(
        model="deepseek-v4-flash", base_url="https://api.deepseek.com",
        max_output_tokens=4096, thinking_enabled=enabled,
    ) == {
        "max_tokens": 4096,
        "extra_body": {"thinking": {"type": "enabled" if enabled else "disabled"}},
    }


def test_other_provider_preserves_limit_and_reports_unmapped_control(caplog) -> None:
    from voice_agent.llm_config import completion_options

    assert completion_options(
        model="local-model", base_url="http://localhost:1234/v1",
        max_output_tokens=2048, thinking_enabled=False,
    ) == {"max_completion_tokens": 2048}
    assert "controle não aplicado" in caplog.text


def test_gpt_6_luna_chat_tools_disable_reasoning() -> None:
    from voice_agent.llm_config import completion_options

    assert completion_options(
        model="gpt-6-luna", base_url="https://api.openai.com/v1",
        max_output_tokens=256, thinking_enabled=False,
    ) == {"max_completion_tokens": 256, "reasoning_effort": "none"}


def test_gpt_6_luna_chat_tools_reject_unsupported_reasoning() -> None:
    from voice_agent.llm_config import completion_options

    with pytest.raises(ValueError, match="LLM_THINKING_ENABLED=false"):
        completion_options(
            model="gpt-6-luna", base_url="https://api.openai.com/v1",
            max_output_tokens=256, thinking_enabled=True,
        )


@pytest.mark.parametrize("tier", ["default", "fast"])
@pytest.mark.parametrize("base_url", ["https://api.deepseek.com", "http://localhost:1234/v1"])
def test_explicit_service_tier_rejects_other_endpoints(tier: str, base_url: str) -> None:
    from voice_agent.llm_config import completion_options

    with pytest.raises(ValueError, match="LLM_SERVICE_TIER=default/fast requires"):
        completion_options(
            model="selected-model", base_url=base_url,
            max_output_tokens=256, thinking_enabled=False, service_tier=tier,
        )


def test_invalid_service_tier_is_not_silently_ignored() -> None:
    from voice_agent.llm_config import completion_options

    with pytest.raises(ValueError, match="LLM_SERVICE_TIER must be"):
        completion_options(
            model="gpt-6-luna", base_url="https://api.openai.com/v1",
            max_output_tokens=256, thinking_enabled=False, service_tier="fats",
        )
