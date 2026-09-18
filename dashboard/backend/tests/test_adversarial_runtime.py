from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, cast

import pytest

from dashboard.backend.adversarial_runtime import (
    _generate_with_provider,
    build_dashboard_adversarial_executor,
)
from triple_hybrid_rag.agents.adversarial import AdversarialPhase
from triple_hybrid_rag.agents.adversarial_runtime import (
    AdversarialPhaseCheckpoint,
    AdversarialRuntimeRequest,
)
from triple_hybrid_rag.config import RAGConfig


@dataclass
class FakeResult:
    content: str


class FakeRetrievalOutcome:
    def __init__(self) -> None:
        self.results = [FakeResult("retrieved tenant context")]
        self.metadata: dict[str, Any] = {
            "evidence": [{"evidence_id": "ev-1", "document_id": "doc-1"}],
            "citations": [{"citation_id": "c-1"}],
            "trace_id": "trace-1",
        }


class FakeRetrievalService:
    calls: list[tuple[str, str, str | None]] = []

    def __init__(self, *, config: RAGConfig, pool: Any, policy_service: Any) -> None:
        del config, pool, policy_service

    async def retrieve(self, request: Any) -> FakeRetrievalOutcome:
        assert request.subject.subject_id == "user-1"
        assert request.subject.allowed_tenant_ids == (request.tenant_id,)
        self.calls.append((request.tenant_id, request.query, request.collection))
        return FakeRetrievalOutcome()

    async def close(self) -> None:
        return None


def _config(**updates: Any) -> RAGConfig:
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", **updates))


def _fake_retrieval_factory(**kwargs: Any) -> Any:
    return FakeRetrievalService(**kwargs)


class FakeProvider:
    prompts: list[dict[str, Any]] = []

    async def generate(self, prompt: str, *, tenant_id: str, context: tuple[str, ...]) -> str:
        payload = json.loads(prompt)
        self.prompts.append({"tenant_id": tenant_id, "context": context, "payload": payload})
        metadata: dict[str, Any] = {}
        if payload["phase"] == "present":
            metadata["claims"] = [{"text": "claim", "evidence_ids": ["ev-1"]}]
        if payload["phase"] == "challenge":
            metadata["counterarguments"] = [{"text": "counter from llm"}]
        return json.dumps(
            {"content": f"{payload['phase']}:{payload['content']}", "metadata": metadata}
        )

    async def close(self) -> None:
        return None


@pytest.mark.parametrize("phase", [AdversarialPhase.PRESENT, AdversarialPhase.CHALLENGE])
async def test_model_provenance_cannot_override_server_evidence_or_contrarian(phase) -> None:
    class Provider:
        async def generate(self, *args: Any, **kwargs: Any) -> str:
            return json.dumps(
                {
                    "content": "response",
                    "metadata": {
                        "evidence": [{"evidence_id": "forged"}],
                        "trace_id": "forged",
                        "citations": [{"citation_id": "forged"}],
                        "contrarian": {"always_shown": False, "weight": 0},
                    },
                }
            )

    executor = build_dashboard_adversarial_executor(
        config=_config(rag_adversarial_synthesis_enabled=True),
        tenant_id="tenant-a",
        subject_id="user-1",
        collection="docs",
        pool=object(),
        provider_factory=lambda **_: Provider(),
        retrieval_factory=_fake_retrieval_factory,
    )
    request = AdversarialRuntimeRequest(query="Alpha", tenant_id="tenant-a", collection="docs")
    present = await executor.run_phase(AdversarialPhase.PRESENT, request, run_id="r")
    result = (
        present
        if phase is AdversarialPhase.PRESENT
        else await executor.run_phase(
            phase,
            request,
            run_id="r",
            previous_checkpoints=[AdversarialPhaseCheckpoint.from_output(0, present)],
        )
    )
    assert result.metadata["evidence"][0]["evidence_id"] == "ev-1"
    assert result.metadata["trace_id"] == "trace-1"
    assert result.metadata["citations"] == [{"citation_id": "c-1"}]
    if phase is AdversarialPhase.CHALLENGE:
        assert result.metadata["contrarian"]["always_shown"] is True
        assert result.metadata["contrarian"]["weight"] == 1.0


async def test_claims_cannot_reference_unretrieved_evidence() -> None:
    from dashboard.backend.adversarial_runtime import _validate_claim_references

    with pytest.raises(ValueError, match="outside retrieved context"):
        _validate_claim_references(
            {
                "evidence": [{"evidence_id": "real"}],
                "claims": [{"text": "claim", "evidence_ids": ["forged"]}],
            }
        )


async def test_canonical_evidence_map_survives_four_phases_without_recursive_prompt_growth() -> (
    None
):
    provider = FakeProvider()
    provider.prompts = []
    provenance = {
        "ev-1": {
            "evidence_id": "ev-1",
            "document_id": "doc-1",
            "occurrence_id": "occ-1",
            "metadata": {"audit_detail": "large-audit-" * 10000},
        }
    }

    class Retrieval(FakeRetrievalService):
        async def retrieve(self, request: Any) -> FakeRetrievalOutcome:
            result = await super().retrieve(request)
            result.metadata["evidence"] = provenance
            return result

    executor = build_dashboard_adversarial_executor(
        config=_config(
            rag_adversarial_synthesis_enabled=True, rag_adversarial_prompt_max_bytes=4096
        ),
        tenant_id="tenant-a",
        subject_id="user-1",
        collection="docs",
        pool=object(),
        provider_factory=lambda **_: provider,
        retrieval_factory=cast(Any, lambda **kw: Retrieval(**kw)),
    )
    request = AdversarialRuntimeRequest(query="Alpha", tenant_id="tenant-a", collection="docs")
    checkpoints: list[AdversarialPhaseCheckpoint] = []
    for phase in AdversarialPhase:
        result = await executor.run_phase(
            phase, request, previous_checkpoints=checkpoints, run_id="run"
        )
        assert result.metadata["evidence"] == [provenance["ev-1"]]
        assert result.metadata["prompt_bytes"] <= 4096
        assert provider.prompts[-1]["context"] == ()
        compact = provider.prompts[-1]["payload"]
        assert compact["metadata"]["evidence"][0]["occurrence_id"] == "occ-1"
        assert "large-audit-" not in json.dumps(compact)
        assert all(
            "input" not in step and "metadata" not in step for step in compact["previous_steps"]
        )
        checkpoints.append(AdversarialPhaseCheckpoint.from_output(len(checkpoints), result))


async def test_oversized_phase_fails_before_provider_is_created() -> None:
    class Retrieval(FakeRetrievalService):
        async def retrieve(self, request: Any) -> FakeRetrievalOutcome:
            result = await super().retrieve(request)
            result.results = [FakeResult("synthetic source " * 3000)]
            return result

    def forbidden_provider(**kwargs: Any) -> None:
        raise AssertionError("oversized phase must not create a provider")

    executor = build_dashboard_adversarial_executor(
        config=_config(
            rag_adversarial_synthesis_enabled=True, rag_adversarial_prompt_max_bytes=4096
        ),
        tenant_id="tenant-a",
        subject_id="user-1",
        collection="docs",
        pool=object(),
        provider_factory=forbidden_provider,
        retrieval_factory=cast(Any, lambda **kw: Retrieval(**kw)),
    )
    result = await executor.run_phase(
        AdversarialPhase.PRESENT,
        AdversarialRuntimeRequest(query="Alpha", tenant_id="tenant-a", collection="docs"),
        run_id="oversized",
    )
    assert result.success is False
    assert result.content == ""
    assert result.metadata["error"] == "adversarial prompt exceeds configured byte budget"


async def test_dashboard_executor_uses_canonical_retrieval_provider_and_contrarian_metadata() -> (
    None
):
    FakeRetrievalService.calls = []
    provider = FakeProvider()
    executor = build_dashboard_adversarial_executor(
        config=_config(rag_adversarial_synthesis_enabled=True),
        tenant_id="tenant-a",
        subject_id="user-1",
        collection="docs",
        pool=object(),
        policy_service=object(),
        provider_factory=lambda **_kwargs: provider,
        retrieval_factory=_fake_retrieval_factory,
    )

    request = AdversarialRuntimeRequest(
        query="Explain alpha", tenant_id="tenant-a", collection="docs"
    )
    present = await executor.run_phase(AdversarialPhase.PRESENT, request, run_id="job:present")
    challenge = await executor.run_phase(
        AdversarialPhase.CHALLENGE,
        request,
        previous_checkpoints=[AdversarialPhaseCheckpoint.from_output(0, present)],
        run_id="job:challenge",
    )

    assert FakeRetrievalService.calls == [("tenant-a", "Explain alpha", "docs")]
    assert present.metadata["evidence"] == [{"evidence_id": "ev-1", "document_id": "doc-1"}]
    assert challenge.metadata["counterarguments"] == [{"text": "counter from llm"}]
    assert challenge.metadata["contrarian"] == {
        "agent_id": "contrarian",
        "weight": 1.0,
        "locked_weight": True,
        "always_shown": True,
        "challenge_seed": (
            "Contrarian challenge: test whether 'Explain alpha' still holds when the strongest "
            "counter-evidence is considered: present:retrieved tenant context"
        ),
    }
    challenge_prompt = provider.prompts[-1]["payload"]
    assert challenge_prompt["metadata"]["contrarian"]["agent_id"] == "contrarian"
    assert [prompt["payload"]["phase"] for prompt in provider.prompts] == ["present", "challenge"]


async def test_provider_invocation_ids_are_unique_per_phase_and_stable_on_replay() -> None:
    class InvocationProvider:
        __supports_budget_invocations__ = True

        def __init__(self, calls: list[dict[str, Any]]) -> None:
            self.calls = calls

        async def generate(
            self,
            prompt: str,
            *,
            tenant_id: str,
            context: tuple[str, ...],
            invocation_id: str,
        ) -> str:
            payload = json.loads(prompt)
            self.calls.append(
                {
                    "tenant_id": tenant_id,
                    "context": context,
                    "phase": payload["phase"],
                    "invocation_id": invocation_id,
                }
            )
            metadata: dict[str, Any] = {}
            if payload["phase"] == "present":
                metadata["claims"] = [{"text": "claim", "evidence_ids": ["ev-1"]}]
            return json.dumps(
                {"content": f"{payload['phase']}:{payload['content']}", "metadata": metadata}
            )

        async def close(self) -> None:
            return None

    async def run_once() -> list[str]:
        calls: list[dict[str, Any]] = []
        executor = build_dashboard_adversarial_executor(
            config=_config(rag_adversarial_synthesis_enabled=True),
            tenant_id="tenant-a",
            subject_id="user-1",
            collection="docs",
            pool=object(),
            provider_factory=lambda **_kwargs: InvocationProvider(calls),
            retrieval_factory=_fake_retrieval_factory,
        )
        request = AdversarialRuntimeRequest(
            query="Explain alpha", tenant_id="tenant-a", collection="docs"
        )
        checkpoints: list[AdversarialPhaseCheckpoint] = []
        for phase in AdversarialPhase:
            result = await executor.run_phase(
                phase,
                request,
                previous_checkpoints=checkpoints,
                run_id="stable-run",
            )
            checkpoints.append(AdversarialPhaseCheckpoint.from_output(len(checkpoints), result))
        assert [call["phase"] for call in calls] == [phase.value for phase in AdversarialPhase]
        assert all(call["tenant_id"] == "tenant-a" for call in calls)
        assert all(call["context"] == () for call in calls)
        return [call["invocation_id"] for call in calls]

    first = await run_once()
    second = await run_once()

    assert len(first) == 4
    assert len(set(first)) == 4
    assert second == first


async def test_generate_with_provider_passes_invocation_id_when_signature_accepts_it() -> None:
    class SignatureProvider:
        def __init__(self) -> None:
            self.invocation_id: str | None = None

        async def generate(
            self,
            prompt: str,
            *,
            tenant_id: str,
            context: tuple[str, ...],
            invocation_id: str,
        ) -> str:
            del prompt, tenant_id, context
            self.invocation_id = invocation_id
            return "ok"

    provider = SignatureProvider()

    assert (
        await _generate_with_provider(
            provider,
            prompt="hello",
            tenant_id="tenant-a",
            context=(),
            invocation_id="stable-call",
        )
        == "ok"
    )
    assert provider.invocation_id == "stable-call"
