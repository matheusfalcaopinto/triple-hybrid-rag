from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.agents import AutonomousOrchestrationLoop as ExportedLoop
from triple_hybrid_rag.agents.orchestration_loop import (
    AutonomousOrchestrationLoop,
    InMemoryOrchestrationQueue,
    InvestigationQueueAdapter,
    LoopLifecycleState,
    OrchestrationGap,
    OrchestrationPlan,
    OrchestrationWorkItem,
    OrchestrationWriteResult,
)
from triple_hybrid_rag.cli import main


def _load_investigation_queue_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "investigation_queue.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.investigation_queue", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_loop_processes_work_item_through_injected_stages() -> None:
    calls: list[str] = []
    queue = InMemoryOrchestrationQueue(
        (OrchestrationWorkItem("item-1", "verify Acme headquarters", tenant_id="tenant-a"),)
    )

    def planner(item: OrchestrationWorkItem) -> Mapping[str, Any]:
        calls.append(f"plan:{item.item_id}")
        return {"objective": item.objective, "steps": ("fetch sources", "extract facts")}

    async def fetcher(item: OrchestrationWorkItem, plan: OrchestrationPlan) -> Mapping[str, Any]:
        calls.append(f"fetch:{plan.steps[0]}")
        return {"source": "fixture", "text": f"{item.objective} is Paris"}

    def extractor(
        item: OrchestrationWorkItem,
        plan: OrchestrationPlan,
        fetched: object,
    ) -> Mapping[str, Any]:
        calls.append(f"extract:{item.tenant_id}:{len(plan.steps)}")
        return {"fact": "Acme headquarters is Paris", "raw": fetched}

    def writer(
        item: OrchestrationWorkItem,
        plan: OrchestrationPlan,
        extracted: object,
    ) -> OrchestrationWriteResult:
        calls.append(f"write:{item.item_id}:{plan.objective}:{bool(extracted)}")
        return OrchestrationWriteResult(record_id="record-1", metadata={"sink": "memory"})

    loop = AutonomousOrchestrationLoop(
        queue=queue,
        planner=planner,
        fetcher=fetcher,
        extractor=extractor,
        writer=writer,
    )

    result = await loop.start(max_iterations=1)

    assert calls == [
        "plan:item-1",
        "fetch:fetch sources",
        "extract:tenant-a:2",
        "write:item-1:verify Acme headquarters:True",
    ]
    assert result.success is True
    assert result.reason == "max_iterations_reached"
    assert result.status.state is LoopLifecycleState.STOPPED
    assert result.status.iteration_count == 1
    assert result.status.processed_count == 1
    assert result.status.queue_depth == 0
    assert result.results[0].write_result is not None
    assert result.results[0].write_result.record_id == "record-1"


@pytest.mark.asyncio
async def test_gap_detector_queues_follow_up_items_deterministically() -> None:
    queue = InMemoryOrchestrationQueue((OrchestrationWorkItem("root", "research root"),))

    def gap_detector(
        item: OrchestrationWorkItem,
        plan: OrchestrationPlan,
        extracted: object,
        write_result: OrchestrationWriteResult,
    ) -> tuple[OrchestrationGap, Mapping[str, object], str]:
        assert item.item_id == "root"
        assert plan.objective == "research root"
        assert extracted is not None
        assert write_result.success is True
        return (
            OrchestrationGap("check source freshness", metadata={"gap": "freshness"}),
            {"objective": "resolve contradiction", "metadata": {"gap": "conflict"}},
            "collect missing citation",
        )

    loop = AutonomousOrchestrationLoop(
        queue=queue,
        fetcher=lambda _item, _plan: {"source": "fixture"},
        extractor=lambda _item, _plan, fetched: {"extracted": fetched},
        writer=lambda _item, _plan, _extracted: OrchestrationWriteResult(record_id="root"),
        gap_detector=gap_detector,
    )

    result = await loop.run(max_iterations=1)
    queued = queue.snapshot()

    assert result.status.queued_followups == 3
    assert result.status.queue_depth == 3
    assert [item.objective for item in queued] == [
        "check source freshness",
        "resolve contradiction",
        "collect missing citation",
    ]
    assert queued[0].source == "gap_detector"
    assert queued[0].metadata["parent_item_id"] == "root"
    assert result.results[0].follow_up_items == queued


@pytest.mark.asyncio
async def test_stop_status_and_injected_sleep_are_deterministic() -> None:
    sleep_calls: list[float] = []

    async def sleeper(seconds: float) -> None:
        sleep_calls.append(seconds)

    loop = AutonomousOrchestrationLoop(
        queue=InMemoryOrchestrationQueue((OrchestrationWorkItem("item-1", "objective"),)),
        sleeper=sleeper,
        sleep_seconds=0.25,
    )

    initial = loop.status()
    result = await loop.start(max_iterations=1)
    stopped = loop.stop()

    assert initial.to_dict() == {
        "state": "stopped",
        "iteration_count": 0,
        "processed_count": 0,
        "queued_followups": 0,
        "queue_depth": 1,
        "stop_requested": False,
        "last_error": None,
    }
    assert sleep_calls == [0.25]
    assert result.status.state is LoopLifecycleState.STOPPED
    assert stopped.stop_requested is True
    assert stopped.state is LoopLifecycleState.STOPPED


@pytest.mark.asyncio
async def test_stage_errors_are_captured_in_status_and_results() -> None:
    def planner(item: OrchestrationWorkItem) -> OrchestrationPlan:
        raise RuntimeError(f"planner failed for {item.item_id}")

    loop = AutonomousOrchestrationLoop(
        queue=InMemoryOrchestrationQueue((OrchestrationWorkItem("broken", "bad work"),)),
        planner=planner,
    )

    result = await loop.run(max_iterations=1)

    assert result.success is False
    assert result.status.processed_count == 1
    assert result.status.last_error == "RuntimeError: planner failed for broken"
    assert result.results[0].success is False
    assert result.results[0].error == "RuntimeError: planner failed for broken"


@pytest.mark.asyncio
async def test_loop_processes_leased_investigation_queue_work_item() -> None:
    investigation_queue = _load_investigation_queue_module()
    in_memory_investigation_queue = cast(Any, investigation_queue).InMemoryInvestigationQueue
    investigation_queue_config = cast(Any, investigation_queue).InvestigationQueueConfig
    investigation_topic = cast(Any, investigation_queue).InvestigationTopic

    now = datetime(2026, 5, 15, 12, 0, 0)
    source_queue = in_memory_investigation_queue(
        config=investigation_queue_config(
            lease_duration=timedelta(minutes=10),
            agent_kind="graph_investigator",
        )
    )
    enqueue_result = source_queue.enqueue_topic(
        investigation_topic(
            tenant_id="tenant-a",
            topic="Acme HQ Location",
            contradiction_count=2,
            source_credibility_gap=0.5,
            metadata={"finding_ids": ("finding-1", "finding-2")},
        ),
        now=now,
    )
    assert enqueue_result.accepted is True
    assert enqueue_result.item is not None

    observed: list[OrchestrationWorkItem] = []

    def writer(
        item: OrchestrationWorkItem,
        plan: OrchestrationPlan,
        extracted: object,
    ) -> OrchestrationWriteResult:
        del plan, extracted
        observed.append(item)
        return OrchestrationWriteResult(record_id="investigation-record")

    adapter = InvestigationQueueAdapter(
        source_queue,
        tenant_id="tenant-a",
        now=now + timedelta(minutes=1),
        lease_owner="loop-test",
    )
    loop = AutonomousOrchestrationLoop(
        queue=adapter,
        fetcher=lambda _item, _plan: {"source": "fixture"},
        extractor=lambda _item, _plan, fetched: {"extracted": fetched},
        writer=writer,
    )

    result = await loop.run(max_iterations=1)

    assert result.success is True
    assert result.status.processed_count == 1
    assert result.status.queue_depth == 0
    assert source_queue.state().leased_count == 1
    assert len(observed) == 1
    work_item = observed[0]
    assert work_item.source == "investigation_queue"
    assert work_item.objective == "Acme HQ Location"
    assert work_item.tenant_id == "tenant-a"
    assert work_item.item_id == work_item.metadata["dispatch_id"]
    assert work_item.metadata["queue_item_id"] == enqueue_result.item.item_id
    assert work_item.metadata["agent_kind"] == "graph_investigator"
    assert work_item.metadata["topic_key"] == "acme_hq_location"
    assert work_item.metadata["priority_score"] == 1.0
    assert work_item.metadata["investigation_dispatch"]["metadata"] == {
        "lease_owner": "loop-test",
        "queue_status": "leased",
    }
    assert result.results[0].item.to_dict()["metadata"]["dispatch_id"] == work_item.item_id


def test_public_exports_follow_wave_9_agents_package_pattern() -> None:
    assert ExportedLoop is AutonomousOrchestrationLoop


def test_cli_loop_status_outputs_safe_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["thr", "loop", "status", "--json"])

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "command": "loop status",
        "external_services_used": False,
        "loop": {
            "iteration_count": 0,
            "last_error": None,
            "processed_count": 0,
            "queue_depth": 0,
            "queued_followups": 0,
            "state": "stopped",
            "stop_requested": False,
        },
        "status": "stopped",
    }


def test_cli_loop_start_is_bounded_and_provider_free(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["thr", "loop", "start", "--max-iterations", "1", "--json"])

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "loop start"
    assert payload["status"] == "pass"
    assert payload["external_services_used"] is False
    assert payload["reason"] == "idle"
    assert payload["loop"] == {
        "iteration_count": 1,
        "last_error": None,
        "processed_count": 0,
        "queue_depth": 0,
        "queued_followups": 0,
        "state": "stopped",
        "stop_requested": False,
    }
    assert payload["results"] == []
