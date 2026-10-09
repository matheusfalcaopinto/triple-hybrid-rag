from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import voice_agent.call_validation.runner as runner
from voice_agent.call_validation import rehearsal
from voice_agent.call_validation.rehearsal import (
    RehearsalBudget,
    RehearsalBudgetExceeded,
    _junit_result,
)


def test_budget_reservations_survive_reopen_and_reject_request_61(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite3"
    budget = RehearsalBudget(path, create=True)
    assert budget.reserve_llm_request("providers") == 1
    budget = RehearsalBudget(path)
    for index in range(2, 61):
        assert budget.reserve_llm_request("providers") == index
    with pytest.raises(RehearsalBudgetExceeded):
        budget.reserve_llm_request("providers")
    assert budget.snapshot()["reserved_llm_requests"] == 60
    with pytest.raises(FileExistsError):
        RehearsalBudget(path, create=True)


def test_budget_exhausted_time_rejects_before_reservation(tmp_path: Path) -> None:
    budget = RehearsalBudget(tmp_path / "budget.sqlite3", create=True)
    with sqlite3.connect(budget.path) as connection:
        connection.execute("UPDATE rehearsal_budget SET started = started - 601")
    with pytest.raises(RehearsalBudgetExceeded):
        budget.reserve_llm_request("providers")
    assert budget.snapshot()["reserved_llm_requests"] == 0
    assert budget.remaining_seconds() == 0


@pytest.mark.parametrize(
    "content,exit_code,status",
    [
        (None, 0, "INCONCLUSIVE"),
        ("not xml", 0, "INCONCLUSIVE"),
        ("<testsuite/>", 0, "FAIL"),
        ("<testsuite><testcase><skipped/></testcase></testsuite>", 0, "FAIL"),
        ("<testsuite><testcase><failure/></testcase></testsuite>", 1, "FAIL"),
        ("<testsuite><testcase/></testsuite>", 1, "FAIL"),
        ("<testsuite><testcase/></testsuite>", 0, "PASS"),
    ],
)
def test_deterministic_receipt_requires_executed_assertions(
    tmp_path: Path,
    content: str | None,
    exit_code: int,
    status: str,
) -> None:
    path = tmp_path / "junit.xml"
    if content is not None:
        path.write_text(content)
    assert _junit_result(path, exit_code)["status"] == status


def test_orchestration_does_not_retry_or_promote_missing_worker_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "run"
    store = runner.SuiteStore.prepare(run_dir, "+551100000007")
    suite = runner._suite_from_store(root, store)  # noqa: SLF001
    runner._set_metadata(suite, {"expected_llm_model": "gpt-6-luna"})  # noqa: SLF001
    store.close()
    monkeypatch.setenv("LLM_MODEL", "gpt-6-luna")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        env = kwargs["env"]  # type: ignore[index]
        assert env["PYTHONPATH"].split(":")[0] == str(root / "src")
        assert env["LLM_MODEL"] == "gpt-6-luna"
        assert "OPENAI_MODEL" not in env
        assert "OPENAI_BASE_URL" not in env
        if "pytest" in command:
            junit = Path(
                next(part.split("=", 1)[1] for part in command if part.startswith("--junitxml="))
            )
            junit.write_text("<testsuite><testcase/></testsuite>")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(rehearsal.subprocess, "run", fake_run)
    result = rehearsal.execute_rehearsal(suite, enable_providers=True)
    assert len(commands) == 3
    assert "test_call_controls_composed.py" not in " ".join(commands[0])
    assert "test_call_tools_composed.py" in " ".join(commands[1])
    assert "test_call_suite_watchdog_composed.py" in " ".join(commands[1])
    assert result["layers"]["composed"]["contracts"]["status"] == "PASS"
    assert result["layers"]["composed"]["status"] == "FAIL"
    assert result["layers"]["providers"]["status"] == "BLOCKED"
    assert result["phone_acceptance"] == "NOT_RUN"
    assert result["ready_for_calls"] is False
    assert result["status"] != "PASS"
    with pytest.raises(FileExistsError):
        rehearsal.execute_rehearsal(suite)
    assert len(commands) == 3


def test_worker_secret_values_include_effective_settings_and_child_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.config as config

    settings = {
        "cartesia_api_key": "synthetic-settings-key",
        "supabase_service_role_key": "synthetic-database-key",
        "twilio_auth_token": "synthetic-phone-token",
        "cartesia_voice_id": "public-voice-id",
        "openai_max_output_tokens": 500,
    }
    monkeypatch.setattr(config, "Settings", lambda: SimpleNamespace(model_dump=lambda: settings))
    secrets = rehearsal._worker_secret_values(
        {"LLM_API_KEY": "synthetic-child-key", "OPENAI_MODEL": "public-model"}
    )
    assert set(secrets) == {
        "synthetic-settings-key",
        "synthetic-database-key",
        "synthetic-phone-token",
        "synthetic-child-key",
    }


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
def test_worker_redacts_combined_output_before_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    from urllib.parse import quote

    secret = "synthetic-cartesia-key/with?private=value&suffix"
    encoded = quote(secret, safe="")
    output = tmp_path / "worker.log"
    monkeypatch.setattr(rehearsal, "_worker_secret_values", lambda _env: (secret,))
    original_write = Path.write_text
    persisted: list[str] = []

    def checked_write(path: Path, text: str, *args: object, **kwargs: object) -> int:
        if path == output:
            assert secret not in text and encoded not in text
            persisted.append(text)
        return original_write(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", checked_write)
    ending = (
        "time.sleep(2)" if outcome == "timeout" else f"sys.exit({3 if outcome == 'failure' else 0})"
    )
    command = [
        sys.executable,
        "-c",
        "import logging, os, sys, time; from urllib.parse import quote; "
        "key=os.environ['SYNTHETIC_CREDENTIAL']; "
        "print('stdout value: '+key, flush=True); "
        "print('stderr value: '+key, file=sys.stderr, flush=True); "
        "logging.basicConfig(level=logging.DEBUG); "
        "logging.debug('> X-API-Key: %s', key); "
        "logging.debug('> GET /tts/websocket?api_key=%s&cartesia_version=2026-03-01 HTTP/1.1', "
        "quote(key, safe='')); "
        "print('request=7 latency_ms=1200', flush=True); "
        + ending,
    ]
    args = {
        "cwd": tmp_path,
        "env": {"SYNTHETIC_CREDENTIAL": secret},
        "output": output,
        "timeout": 0.5,
    }
    if outcome == "timeout":
        with pytest.raises(subprocess.TimeoutExpired) as caught:
            rehearsal._run_worker(command, **args)
        assert secret not in str(caught.value.output)
        assert encoded not in str(caught.value.output)
    else:
        result = rehearsal._run_worker(command, **args)
        assert result.returncode == (3 if outcome == "failure" else 0)
        assert secret not in result.stdout and encoded not in result.stdout
    assert len(persisted) == 1
    text = output.read_text()
    assert "stdout value: <redacted>" in text
    assert "stderr value: <redacted>" in text
    assert "> X-API-Key: <redacted>" in text
    assert "api_key=<redacted>&cartesia_version=2026-03-01" in text
    assert "request=7 latency_ms=1200" in text


@pytest.mark.parametrize(
    "role,content",
    [
        ("developer", '{"success": true}'),
        ("tool", '{"status": "pending"}'),
        ("tool", "invalid JSON"),
    ],
)
def test_provider_evidence_rejects_nonfinal_or_wrong_role_tool_result(
    tmp_path: Path,
    role: str,
    content: str,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture
    from voice_agent.call_validation.rehearsal_tools import _consumed_tool_result

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.requests.append(
        {"messages": [{"role": role, "content": content, "tool_call_id": "actual-call"}]}
    )
    delivered = {"tool_call_id": "actual-call", "synthetic_result": {"success": True}}
    with pytest.raises(AssertionError):
        _consumed_tool_result(capture, delivered)
    capture.requests[-1]["messages"] = [
        {"role": "tool", "content": '{"success": true}', "tool_call_id": "actual-call"}
    ]
    assert _consumed_tool_result(capture, delivered) == {"success": True}


def test_provider_evidence_reports_actual_stimulus_boundary(tmp_path: Path) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture
    from voice_agent.call_validation.rehearsal_tools import _pass

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    receipts: list[dict[str, object]] = []
    store = SimpleNamespace(
        record_evidence=lambda kind, payload, **kwargs: receipts.append(payload)
    )
    _pass(
        capture,
        store,
        SimpleNamespace(call_sid="rehearsal"),
        "dtmf",
        stimulus_boundary="real_twilio_deserializer",
        raw="007#",
    )
    assert capture.cases[0]["stimulus_boundary"] == "real_twilio_deserializer"
    assert capture.cases[0]["observations"] == {"raw": "007#"}
    assert receipts == capture.cases


def test_spoken_validation_compacts_tts_chunk_boundaries() -> None:
    from voice_agent.call_validation.rehearsal_tools import _plain, _plain_compact

    spoken = "O  hobby  regist rado  é  cultivar  or qu í de as ."

    assert "orquidea" not in _plain(spoken)
    assert "orquidea" in _plain_compact(spoken)


def test_rehearsal_pipeline_compacts_calculation_answer_chunks() -> None:
    from voice_agent.call_validation.rehearsal_pipeline import _plain_compact

    assert "cem" not in "C em .".lower()
    assert "cem" in _plain_compact("C em .")


@pytest.mark.asyncio
async def test_pending_read_reports_semantic_failure_after_llm_finishes_without_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.call_validation.rehearsal_tools as tools
    from voice_agent.call_validation.rehearsal_pipeline import Capture

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    receipts: list[dict[str, object]] = []

    class Store:
        def record_evidence(self, kind: str, payload: object, **kwargs: object) -> None:
            receipts.append({"kind": kind, "payload": payload, **kwargs})

        def arm_case(
            self,
            call_sid: str,
            case_id: str,
            function_name: str,
            stage: str,
        ) -> dict[str, str]:
            arm = {
                "kind": "case_armed",
                "call_sid": call_sid,
                "payload": {
                    "arm_id": "arm-pending-read",
                    "case_id": case_id,
                    "function_name": function_name,
                    "stage": stage,
                },
            }
            receipts.append(arm)
            return {"arm_id": "arm-pending-read"}

        def receipts(self) -> list[dict[str, object]]:
            return receipts

        def read_facts(self, scope: object) -> list[object]:
            return []

    async def fake_text_turn(task: object, text: str) -> None:
        capture.requests.append(
            {"request_id": 1, "messages": [{"role": "user", "content": text}]}
        )
        capture.event("llm_stream_finished", request_id=1, in_flight=0)

    async def fake_until(predicate: object, *, timeout: float = 20) -> None:
        if not predicate():
            raise AssertionError("predicate_not_satisfied")

    monkeypatch.setattr(tools, "_text_turn", fake_text_turn)
    monkeypatch.setattr(tools, "_until", fake_until)

    with pytest.raises(
        AssertionError,
        match="selected_llm_did_not_call_get_customer_facts_for_pending_correction",
    ):
        await tools._pending_read(
            SimpleNamespace(), capture, Store(), SimpleNamespace(call_sid="CA")
        )


@pytest.mark.asyncio
async def test_settled_waits_for_recent_llm_activity_after_audio_quiets(tmp_path: Path) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture, _settled

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.audio.append(b"audio")
    capture.last_audio_at = time.monotonic() - 10
    capture.last_request_at = time.monotonic() - 10
    capture.last_end_at = time.monotonic()

    settled = asyncio.create_task(_settled(capture, 0, timeout=1))
    await asyncio.sleep(0.05)

    assert not settled.done()
    capture.last_end_at = time.monotonic() - 10
    await asyncio.wait_for(settled, timeout=1)


@pytest.mark.asyncio
async def test_settled_waits_for_open_llm_stream_after_audio_quiets(tmp_path: Path) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture, _settled, _TrackedStream

    class DelayedStream:
        def __init__(self) -> None:
            self.sent = False

        def __aiter__(self) -> "DelayedStream":
            return self

        async def __anext__(self) -> object:
            if self.sent:
                raise StopAsyncIteration
            self.sent = True
            await asyncio.sleep(0.15)
            return object()

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.audio.append(b"audio")
    capture.last_audio_at = time.monotonic() - 10
    capture.last_request_at = time.monotonic() - 10
    capture.last_end_at = time.monotonic() - 10
    stream = _TrackedStream(DelayedStream(), capture, request_id=123)

    async def consume_stream() -> None:
        async for _ in stream:
            pass

    settled = asyncio.create_task(_settled(capture, 0, timeout=2))
    consumer = asyncio.create_task(consume_stream())
    await asyncio.sleep(0.05)

    assert capture.llm_streams_in_flight == 1
    assert not settled.done()

    await asyncio.wait_for(consumer, timeout=1)
    assert capture.llm_streams_in_flight == 0
    await asyncio.wait_for(settled, timeout=1)


@pytest.mark.asyncio
async def test_audio_turn_readiness_ignores_idle_audio_before_causal_llm_request(
    tmp_path: Path,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import (
        Capture,
        _wait_for_audio_turn_readiness,
    )

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    events_before = len(capture.events)
    readiness = asyncio.create_task(
        _wait_for_audio_turn_readiness(
            capture,
            audio_before=0,
            requests_before=0,
            events_before=events_before,
            errors_before=0,
            timeout=1,
        )
    )

    capture.audio.append(b"idle")
    idle_at = time.monotonic() - 10
    capture.audio_times.append(idle_at)
    capture.last_audio_at = idle_at
    capture.event("tts_input", text="Você ainda está aí?")
    await asyncio.sleep(0.05)
    assert not readiness.done()

    capture.event("stt_transcription", text=" 8 vezes 12,5,")
    await asyncio.sleep(0.05)
    assert not readiness.done()

    request_started_at = time.monotonic()
    capture.requests.append({"request_id": 1, "monotonic_s": request_started_at})
    capture.last_request_at = request_started_at
    capture.start_llm_stream(1)
    capture.audio.append(b"answer")
    capture.audio_times.append(time.monotonic())
    await asyncio.wait_for(readiness, timeout=1)


@pytest.mark.asyncio
async def test_audio_turn_readiness_reports_missing_stt_before_missing_llm(
    tmp_path: Path,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import (
        Capture,
        _wait_for_audio_turn_readiness,
    )

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )

    with pytest.raises(AssertionError, match="expected_stt_transcription_not_observed"):
        await _wait_for_audio_turn_readiness(
            capture,
            audio_before=0,
            requests_before=0,
            events_before=0,
            errors_before=0,
            timeout=0.05,
        )


@pytest.mark.asyncio
async def test_audio_turn_readiness_reports_missing_llm_after_stt(
    tmp_path: Path,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import (
        Capture,
        _wait_for_audio_turn_readiness,
    )

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.event("stt_transcription", text=" 8 vezes 12,5,")

    with pytest.raises(AssertionError, match="audio_did_not_trigger_llm"):
        await _wait_for_audio_turn_readiness(
            capture,
            audio_before=0,
            requests_before=0,
            events_before=0,
            errors_before=0,
            timeout=0.05,
        )


@pytest.mark.asyncio
async def test_audio_turn_readiness_rejects_llm_text_without_new_audio(
    tmp_path: Path,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import (
        Capture,
        _spoken_since,
        _wait_for_audio_turn_readiness,
    )

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.audio.append(b"idle")
    capture.audio_times.append(time.monotonic() - 10)
    capture.spoken.append("Cem.")
    capture.spoken_times.append(time.monotonic() - 10)
    capture.event("stt_transcription", text=" 8 vezes 12,5,")
    request_started_at = time.monotonic()
    capture.requests.append({"request_id": 1, "monotonic_s": request_started_at})
    capture.last_request_at = request_started_at
    capture.start_llm_stream(1)
    capture.spoken.append("Cem.")
    capture.spoken_times.append(time.monotonic())

    assert _spoken_since(capture, 0, request_started_at) == "Cem."
    with pytest.raises(AssertionError, match="llm_response_audio_not_observed"):
        await _wait_for_audio_turn_readiness(
            capture,
            audio_before=0,
            requests_before=0,
            events_before=0,
            errors_before=0,
            timeout=0.05,
        )


@pytest.mark.asyncio
async def test_settled_waits_for_pending_llm_request_after_idle_audio(
    tmp_path: Path,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture, _settled

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.audio.append(b"idle")
    capture.last_audio_at = time.monotonic() - 10
    capture.last_request_at = time.monotonic() - 10
    capture.last_end_at = time.monotonic() - 10
    capture.llm_requests_in_flight = 1

    settled = asyncio.create_task(_settled(capture, 0, timeout=1))
    await asyncio.sleep(0.05)
    assert not settled.done()

    capture.llm_requests_in_flight = 0
    await asyncio.wait_for(settled, timeout=1)


@pytest.mark.parametrize("parallel,duplicates", [(False, False), (True, False), (False, True)])
def test_uncertain_reconciliation_requires_causal_llm_read_and_one_task(
    tmp_path: Path,
    parallel: bool,
    duplicates: bool,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture
    from voice_agent.call_validation.rehearsal_tools import _reconciliation_read

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    uncertain = {"tool_call_id": "write", "function_name": "create_task"}
    result = {"success": True, "tasks": [{"title": "unique"}] * (2 if duplicates else 1)}
    read = {
        "tool_call_id": "read",
        "function_name": "get_pending_tasks",
        "synthetic_result": result,
    }
    uncertainty_message = {
        "role": "tool",
        "tool_call_id": "write",
        "content": '{"error": "tool_execution_uncertain"}',
    }
    read_call = {"role": "assistant", "tool_calls": [{"id": "read"}]}
    capture.requests = [
        {"messages": [uncertainty_message, *([read_call] if parallel else [])]},
        {
            "messages": [
                uncertainty_message,
                read_call,
                {"role": "tool", "tool_call_id": "read", "content": json.dumps(result)},
            ]
        },
    ]
    assert _reconciliation_read(capture, [uncertain], uncertain, "unique") is None
    if parallel or duplicates:
        with pytest.raises(AssertionError):
            _reconciliation_read(capture, [uncertain, read], uncertain, "unique")
    else:
        receipt = _reconciliation_read(capture, [uncertain, read], uncertain, "unique")
        assert receipt is not None
        assert receipt["matching_tasks"] == [{"title": "unique"}]


@pytest.mark.asyncio
async def test_provider_boundary_reserves_before_dispatch_and_recovers_after_fault(
    tmp_path: Path,
) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture, _provider_factories

    budget = RehearsalBudget(tmp_path / "budget.sqlite3", create=True)
    observed_counts: list[int] = []

    class LLM:
        Settings = object

        async def get_chat_completions(self, context: object) -> str:
            observed_counts.append(budget.snapshot()["reserved_llm_requests"])
            return "actual_boundary_result"

    bot = SimpleNamespace(
        OpenAILLMService=LLM,
        CartesiaSTTService=object,
        CartesiaTTSService=SimpleNamespace(InputParams=object),
    )
    capture = Capture(tmp_path, budget, "providers")
    capture.faults["llm"] = True
    llm = _provider_factories(bot, capture, True)["OpenAILLMService"]()
    context = SimpleNamespace(messages=[{"role": "user", "content": "teste"}])
    with pytest.raises(RuntimeError, match="controlled_rehearsal_llm_failure"):
        await llm.get_chat_completions(context)
    assert observed_counts == []
    assert budget.snapshot()["reserved_llm_requests"] == 1
    assert await llm.get_chat_completions(context) == "actual_boundary_result"
    assert observed_counts == [2]
    assert capture.requests[0]["provider_dispatched"] is False
    assert capture.requests[1]["provider_dispatched"] is True
    with sqlite3.connect(budget.path) as connection:
        connection.execute("UPDATE rehearsal_budget SET requests = 60")
    with pytest.raises(RehearsalBudgetExceeded):
        await llm.get_chat_completions(context)
    assert observed_counts == [2]


@pytest.mark.asyncio
async def test_tts_fault_injection_is_one_shot_and_next_synthesis_is_not_fabricated(
    tmp_path: Path,
) -> None:
    from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSStoppedFrame

    from voice_agent.call_validation.rehearsal_pipeline import Capture, _provider_factories

    class TTS:
        InputParams = object

        async def run_tts(self, text: str, context_id: str):
            yield TTSAudioRawFrame(
                audio=b"\x01\x00" * 160, sample_rate=8000, num_channels=1, context_id=context_id
            )

    bot = SimpleNamespace(
        OpenAILLMService=SimpleNamespace(Settings=object),
        CartesiaSTTService=object,
        CartesiaTTSService=TTS,
    )
    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    capture.faults["tts"] = True
    tts = _provider_factories(bot, capture, True)["CartesiaTTSService"]()
    failed = [frame async for frame in tts.run_tts("falha", "failed")]
    assert [type(frame) for frame in failed] == [ErrorFrame, TTSStoppedFrame]
    successful = [frame async for frame in tts.run_tts("próximo turno", "next")]
    assert len(successful) == 1
    assert isinstance(successful[0], TTSAudioRawFrame)
    assert capture.spoken == ["falha", "próximo turno"]


@pytest.mark.asyncio
async def test_stt_fault_drops_only_armed_audio_and_preserves_next_turn(tmp_path: Path) -> None:
    from pipecat.frames.frames import ErrorFrame, TranscriptionFrame

    from voice_agent.call_validation.rehearsal_pipeline import Capture, _provider_factories

    forwarded: list[bytes] = []

    class STT:
        async def run_stt(self, audio: bytes):
            forwarded.append(audio)
            yield TranscriptionFrame(text="oito", user_id="caller", timestamp="now")

        async def push_frame(self, frame: object) -> None:
            pass

    bot = SimpleNamespace(
        OpenAILLMService=SimpleNamespace(Settings=object),
        CartesiaSTTService=STT,
        CartesiaTTSService=SimpleNamespace(InputParams=object),
    )
    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "providers"
    )
    stt = _provider_factories(bot, capture, True)["CartesiaSTTService"]()
    capture.faults["stt"] = True
    failed = [frame async for frame in stt.run_stt(b"first")]
    assert len(failed) == 1 and isinstance(failed[0], ErrorFrame)
    assert [frame async for frame in stt.run_stt(b"more_failed_audio")] == []
    assert forwarded == []
    capture.faults.pop("stt")
    successful = [frame async for frame in stt.run_stt(b"next_turn")]
    assert forwarded == [b"next_turn"]
    await stt.push_frame(successful[0])
    assert capture.events[-1]["event"] == "stt_transcription"
    assert capture.events[-1]["text"] == "oito"


def test_captured_context_redacts_credentials_without_changing_live_context(tmp_path: Path) -> None:
    from voice_agent.call_validation.rehearsal_pipeline import Capture

    capture = Capture(
        tmp_path,
        RehearsalBudget(tmp_path / "budget.sqlite3", create=True),
        "composed",
        private_values=("551100000007", "key-private"),
    )
    context = SimpleNamespace(messages=[{"role": "user", "content": "551100000007 key-private"}])
    capture.request(context, provider_dispatched=False)
    assert context.messages[0]["content"] == "551100000007 key-private"
    saved = (tmp_path / "llm-contexts.json").read_text()
    assert "551100000007" not in saved and "key-private" not in saved


@pytest.mark.asyncio
async def test_offline_tts_preserves_tool_only_end_retention_and_spoken_audio_order(
    tmp_path: Path,
) -> None:
    from pipecat.frames.frames import (
        DataFrame,
        EndFrame,
        Frame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
        TTSAudioRawFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    from voice_agent.call_validation.rehearsal_pipeline import (
        Capture,
        _provider_factories,
        _until,
    )

    class Output(FrameProcessor):
        def __init__(self) -> None:
            super().__init__()
            self.frames: list[Frame] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            self.frames.append(frame)
            await self.push_frame(frame, direction)

    capture = Capture(
        tmp_path, RehearsalBudget(tmp_path / "budget.sqlite3", create=True), "composed"
    )
    bot = SimpleNamespace(
        OpenAILLMService=SimpleNamespace(Settings=object),
        CartesiaSTTService=object,
        CartesiaTTSService=SimpleNamespace(InputParams=object),
    )
    service = _provider_factories(bot, capture, False)["CartesiaTTSService"]()
    output = Output()
    task = PipelineTask(
        Pipeline([service, output]),
        params=PipelineParams(audio_out_sample_rate=8000),
        enable_tracing=False,
    )
    running = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        tool_end, marker = LLMFullResponseEndFrame(), DataFrame()
        await task.queue_frames([LLMFullResponseStartFrame(), tool_end, marker])
        await _until(lambda: marker in output.frames, timeout=2)
        assert tool_end not in output.frames
        assert tool_end in service._pending_llm_response_end_frames.values()
        assert not any(isinstance(frame, TTSAudioRawFrame) for frame in output.frames)
        assert capture.spoken == []

        spoken_end = LLMFullResponseEndFrame()
        await task.queue_frames(
            [LLMFullResponseStartFrame(), LLMTextFrame("Resultado pronto."), spoken_end]
        )
        await _until(lambda: spoken_end in output.frames, timeout=2)
        audio_index = next(
            index
            for index, frame in enumerate(output.frames)
            if isinstance(frame, TTSAudioRawFrame)
        )
        assert audio_index < output.frames.index(spoken_end)
        assert tool_end not in output.frames
        assert capture.spoken == ["Resultado pronto."]
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(running, timeout=3)


@pytest.mark.asyncio
async def test_composed_rehearsal_uses_real_pipeline_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.bot as bot
    from voice_agent.call_validation.rehearsal_pipeline import run_pipeline_rehearsal
    from voice_agent.call_validation.store import SuiteStore

    def reject_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("offline_rehearsal_attempted_network")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_network)
    monkeypatch.delenv("VOICE_AGENT_TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("VOICE_AGENT_TOOL_DENYLIST", raising=False)
    monkeypatch.setattr(bot.SETTINGS, "custom_prompt_file", "PROMPT_v4.md")
    monkeypatch.setattr(bot.SETTINGS, "tts_provider", "cartesia")
    monkeypatch.setattr(bot.SETTINGS, "openai_model", "deepseek-v4-flash")
    monkeypatch.setattr(bot.SETTINGS, "openai_base_url", "https://api.deepseek.com")
    monkeypatch.setattr(bot.SETTINGS, "openai_api_key", "offline-key")
    store = SuiteStore.prepare(tmp_path / "run", "+551100000007")
    budget = RehearsalBudget(store.db_path, create=True)
    store.close()

    result = await run_pipeline_rehearsal(tmp_path / "composed", budget, providers=False)

    assert result["status"] == "PASS", result
    assert [case["id"] for case in result["cases"]] == [
        "composed_read",
        "composed_silent_write",
        "composed_dtmf",
    ]
    assert result["actual_llm_requests"] == 0
    assert result["budget"]["reserved_llm_requests"] == 4
    requests = json.loads((tmp_path / "composed/llm-contexts.json").read_text())
    assert not any(item.get("role") == "tool" for item in requests[0]["messages"])
    first_call = next(
        item["tool_calls"][0]
        for item in requests[1]["messages"]
        if item.get("role") == "assistant" and item.get("tool_calls")
    )
    assert first_call["function"]["name"] == "get_customer_facts"
    consumed = next(item for item in requests[1]["messages"] if item.get("role") == "tool")
    assert consumed["tool_call_id"] == first_call["id"]
    assert json.loads(consumed["content"])["success"] is True
    assert "seed:initial_preference" in consumed["content"]

    events = [
        json.loads(line) for line in (tmp_path / "composed/events.jsonl").read_text().splitlines()
    ]
    first_tts = next(event for event in events if event["event"] == "tts_input")
    first_end = next(event for event in events if event["event"] == "llm_response_end")
    # No greeting or earlier audio can release the tool-only generation's end.
    assert requests[0]["monotonic_s"] < requests[1]["monotonic_s"]
    assert requests[1]["monotonic_s"] < first_tts["monotonic_s"]
    assert requests[1]["monotonic_s"] < first_end["monotonic_s"]
    context = json.loads((tmp_path / "composed/final-context.json").read_text())
    tool_results = [item for item in context if item.get("role") == "tool"]
    assert len(tool_results) == 2
    assert any("seed:initial_preference" in item["content"] for item in tool_results)
    assert (tmp_path / "composed/output.wav").stat().st_size > 44
    serialized = json.loads((tmp_path / "composed/serialized-audio.json").read_text())
    assert serialized["count"] > 0
    receipts = json.loads((tmp_path / "composed/tool-receipts.json").read_text())
    assert receipts


@pytest.mark.asyncio
async def test_provider_rehearsal_rejects_model_mismatch_against_prepared_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.bot as bot
    from voice_agent.call_validation.rehearsal_pipeline import run_pipeline_rehearsal
    from voice_agent.call_validation.store import SuiteStore

    monkeypatch.setattr(bot.SETTINGS, "custom_prompt_file", "PROMPT_v4.md")
    monkeypatch.setattr(bot.SETTINGS, "tts_provider", "cartesia")
    monkeypatch.setattr(bot.SETTINGS, "openai_model", "deepseek-v4-flash")
    monkeypatch.setattr(bot.SETTINGS, "openai_api_key", "offline-key")
    monkeypatch.setattr(bot.SETTINGS, "cartesia_api_key", "offline-key")
    store = SuiteStore.prepare(tmp_path / "run", "+551100000007")
    suite = runner._suite_from_store(tmp_path, store)  # noqa: SLF001
    runner._set_metadata(suite, {"expected_llm_model": "gpt-6-luna"})  # noqa: SLF001
    budget = RehearsalBudget(store.db_path, create=True)
    store.close()

    result = await run_pipeline_rehearsal(tmp_path / "providers", budget, providers=True)

    assert result == {
        "status": "BLOCKED",
        "reason": "selected_llm_profile_mismatch",
        "expected_llm_model": "gpt-6-luna",
        "actual_llm_model": "deepseek-v4-flash",
    }
