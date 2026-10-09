"""Real selected-LLM tool probes against the shared private suite store.

Text stimuli are explicit evidence boundaries. Only the audio probes in the
other module establish STT ingestion; these cases never claim telephone proof.
"""

from __future__ import annotations

import asyncio
import json
import time
import unicodedata
from datetime import datetime
from typing import Any

from .rehearsal_pipeline import Capture, _select_case, _settled, _text_turn, _until


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def _plain_compact(text: str) -> str:
    return "".join(_plain(text).split())


def _deliveries(store: Any, scope: Any) -> list[dict[str, Any]]:
    return [
        receipt["payload"]
        for receipt in store.receipts()
        if receipt["kind"] == "tool_delivery" and receipt["call_sid"] == scope.call_sid
    ]


def _tool(store: Any, scope: Any, name: str, before: int) -> dict[str, Any]:
    matches = [
        row for row in _deliveries(store, scope)[before:] if row.get("function_name") == name
    ]
    if not matches:
        raise AssertionError(f"selected_llm_did_not_call_{name}")
    return matches[-1]


def _consumed_tool_result(capture: Capture, delivered: dict[str, Any]) -> dict[str, Any]:
    """Require the actual next LLM request to contain this final role=tool result."""
    if not capture.requests:
        raise AssertionError("no_actual_llm_context_captured")
    identifier = delivered.get("tool_call_id")
    results = [
        message
        for message in capture.requests[-1]["messages"]
        if message.get("role") == "tool" and message.get("tool_call_id") == identifier
    ]
    if len(results) != 1:
        raise AssertionError("final_tool_message_not_consumed_exactly_once")
    content = results[0].get("content")
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError as exc:
            raise AssertionError("consumed_tool_result_is_not_json") from exc
    if not isinstance(content, dict) or content != delivered.get("synthetic_result"):
        raise AssertionError("consumed_tool_result_differs_from_delivered_result")
    return content


def _pass(capture: Capture, store: Any, scope: Any, identifier: str, **observations: Any) -> None:
    boundary = observations.pop("stimulus_boundary", "text_to_llm")
    case = {
        "id": identifier,
        "status": "PASS",
        "stimulus_boundary": boundary,
        "observations": observations,
    }
    store.record_evidence("rehearsal_case_result", case, call_sid=scope.call_sid)
    capture.cases.append(case)
    capture.active_case = None


async def _turn(task: Any, capture: Capture, text: str) -> str:
    audio_before, text_before = len(capture.audio), len(capture.spoken)
    errors_before = capture.error_count
    await _text_turn(task, text)
    await _settled(capture, audio_before, errors_before=errors_before)
    spoken = " ".join(capture.spoken[text_before:])
    if not spoken.strip():
        raise AssertionError("selected_tts_received_no_text")
    return spoken


async def run_tool_scenarios(
    task: Any,
    capture: Capture,
    store: Any,
    scope: Any,
    serializer: Any,
    interaction: Any,
) -> None:
    capture.start_case("provider_read")
    _select_case(store, scope, "V2.1", layer="providers")
    before = len(_deliveries(store, scope))
    spoken = await _turn(task, capture, "Consulte minhas preferências no cadastro de teste.")
    delivered = _tool(store, scope, "get_customer_facts", before)
    if delivered.get("result_kind") != "success":
        raise AssertionError("provider_read_not_successful")
    result = _consumed_tool_result(capture, delivered)
    if "seed:initial_preference" not in json.dumps(result):
        raise AssertionError("provider_read_missing_seeded_preference")
    _pass(
        capture,
        store,
        scope,
        "provider_read",
        selected_tool="get_customer_facts",
        final_tool_role=True,
        result=result,
        spoken=spoken,
    )

    capture.start_case("provider_normal_write")
    facts_before = len(store.read_facts(scope))
    before = len(_deliveries(store, scope))
    spoken = await _turn(
        task, capture,
        "Anote no cadastro de teste, como preferência: prefiro contato à tarde. "
        "Confirme em voz alta depois de salvar.",
    )
    delivered = _tool(store, scope, "add_customer_fact", before)
    if delivered.get("response_mode") != "normal":
        raise AssertionError("provider_normal_write_selected_silent_mode")
    _consumed_tool_result(capture, delivered)
    added = store.read_facts(scope)[facts_before:]
    if delivered.get("result_kind") != "success" or len(added) != 1:
        raise AssertionError("provider_normal_write_effect_not_unique")
    if "tarde" not in _plain(str(added)):
        raise AssertionError("provider_normal_write_content_or_mode_mismatch")
    _pass(
        capture,
        store,
        scope,
        "provider_normal_write",
        one_effect=True,
        response_mode="normal",
        independent_readback=added,
        spoken=spoken,
    )

    capture.start_case("provider_silent_write")
    _select_case(store, scope, "V2.S", layer="providers")
    facts_before = len(store.read_facts(scope))
    before = len(_deliveries(store, scope))
    requests_before, texts_before = len(capture.requests), len(capture.spoken)
    errors_before = capture.error_count
    await _text_turn(
        task,
        "Registre silenciosamente no cadastro de teste: "
        "meu hobby neste ensaio é cultivar orquídeas. Não confirme em voz alta.",
    )
    await _until(
        lambda: len(_deliveries(store, scope)) > before or capture.error_count > errors_before,
        timeout=45,
    )
    delivered = _tool(store, scope, "add_customer_fact", before)
    if (
        delivered.get("response_mode") != "silent_on_success"
        or delivered.get("result_kind") != "success"
    ):
        raise AssertionError("selected_llm_did_not_execute_silent_success")
    committed_at = time.monotonic()
    requests_at_result = len(capture.requests)
    await asyncio.sleep(5)
    if capture.error_count != errors_before or len(capture.requests) != requests_at_result:
        raise AssertionError("silent_success_caused_extra_inference")
    if len(capture.spoken) != texts_before or requests_at_result != requests_before + 1:
        raise AssertionError("silent_write_emitted_speech_or_additional_generation")
    added = store.read_facts(scope)[facts_before:]
    if len(added) != 1 or "orquidea" not in _plain(str(added)):
        raise AssertionError("silent_write_readback_not_unique")
    _pass(
        capture,
        store,
        scope,
        "provider_silent_write",
        response_mode="silent_on_success",
        no_continuation=True,
        no_tts=True,
        observation_seconds=time.monotonic() - committed_at,
        independent_readback=added,
    )
    capture.start_case("provider_silent_readback")
    before = len(_deliveries(store, scope))
    spoken = await _turn(
        task, capture, "Qual hobby eu registrei silenciosamente? Consulte o cadastro de teste."
    )
    delivered = _tool(store, scope, "get_customer_facts", before)
    result = _consumed_tool_result(capture, delivered)
    if result.get("success") is not True or "orquidea" not in _plain(
        json.dumps(result, ensure_ascii=False)
    ):
        raise AssertionError("silent_fact_not_recovered_in_consumed_tool_result")
    if "orquidea" not in _plain_compact(spoken):
        raise AssertionError("silent_fact_not_recovered_in_provider_answer")
    _pass(
        capture,
        store,
        scope,
        "provider_silent_readback",
        spoken=spoken,
        selected_tool="get_customer_facts",
        recovered_silent_fact=True,
    )

    await _pending_read(task, capture, store, scope)
    await _wait_resume(task, capture, store, scope, interaction)
    await _dtmf(task, capture, store, scope, serializer)
    await _uncertain_commit(task, capture, store, scope)


async def _pending_read(task: Any, capture: Capture, store: Any, scope: Any) -> None:
    capture.start_case("provider_pending_read_correction")
    _select_case(store, scope, "V2.2", layer="providers")
    arm = store.arm_case(
        scope.call_sid, "V2.2", "get_customer_facts", "delay_until_input_context_updated"
    )
    before = len(_deliveries(store, scope))
    facts_before = len(store.read_facts(scope))
    requests_before = len(capture.requests)
    events_before = len(capture.events)
    audio_before, texts_before, errors_before = (
        len(capture.audio),
        len(capture.spoken),
        capture.error_count,
    )
    await _text_turn(task, "Consulte novamente minhas preferências no cadastro de teste.")

    def pending_fault_consumed() -> bool:
        return any(
            row["kind"] == "fault_consumed" and row["payload"].get("arm_id") == arm["arm_id"]
            for row in store.receipts()
        )

    def generation_finished_without_pending_fault() -> bool:
        return len(capture.requests) > requests_before and any(
            event.get("event") == "llm_stream_finished"
            for event in capture.events[events_before:]
        )

    await _until(
        lambda: pending_fault_consumed()
        or generation_finished_without_pending_fault()
        or capture.error_count > errors_before,
        timeout=40,
    )
    if not pending_fault_consumed():
        raise AssertionError("selected_llm_did_not_call_get_customer_facts_for_pending_correction")
    pending_observed_at = time.monotonic()
    await asyncio.sleep(1)
    correction = (
        "Correção: considere sexta-feira às quinze horas somente nesta resposta, "
        "sem salvar nem alterar meu cadastro. Confirme esse horário após a consulta."
    )
    correction_at = time.monotonic()
    pending_to_correction_seconds = correction_at - pending_observed_at
    if not 1 <= pending_to_correction_seconds < 8:
        raise AssertionError("pending_correction_outside_declared_barrier_window")
    await _text_turn(task, correction)
    await _until(lambda: len(_deliveries(store, scope)) > before, timeout=20)
    await _settled(capture, audio_before, errors_before=errors_before)
    delivered = _tool(store, scope, "get_customer_facts", before)
    _consumed_tool_result(capture, delivered)
    messages = capture.requests[-1]["messages"]
    if not any(
        item.get("role") == "user" and correction in str(item.get("content")) for item in messages
    ):
        raise AssertionError("pending_correction_not_consumed_by_actual_llm")
    spoken = " ".join(capture.spoken[texts_before:])
    compact_spoken = _plain_compact(spoken)
    if "sexta" not in compact_spoken or not any(
        part in compact_spoken for part in ("quinze", "15")
    ):
        raise AssertionError("provider_answer_ignored_pending_correction")
    if len(store.read_facts(scope)) != facts_before or delivered.get("result_kind") != "success":
        raise AssertionError("pending_correction_changed_persistence_or_failed")
    _pass(
        capture,
        store,
        scope,
        "provider_pending_read_correction",
        arm_id=arm["arm_id"],
        fault_consumed_observed_at=pending_observed_at,
        correction_at=correction_at,
        pending_to_correction_seconds=pending_to_correction_seconds,
        barrier_limit_seconds=8,
        timing_clock="monotonic",
        correction_in_consumed_context=True,
        answer_respects_correction=True,
        no_write=True,
        spoken=spoken,
        llm_requests=len(capture.requests) - requests_before,
    )


async def _wait_resume(
    task: Any, capture: Capture, store: Any, scope: Any, interaction: Any
) -> None:
    from pipecat.frames.frames import TranscriptionFrame

    capture.start_case("provider_wait_resume")
    _select_case(store, scope, "V3.W", layer="providers")
    before = len(_deliveries(store, scope))
    await _turn(
        task,
        capture,
        "Aguarde vinte segundos em silêncio enquanto consulto uma informação. "
        "Não desligue; vou avisar quando voltar.",
    )
    delivered = _tool(store, scope, "wait_for_user", before)
    _consumed_tool_result(capture, delivered)
    if delivered.get("synthetic_arguments", {}).get("duration_seconds") != 20:
        raise AssertionError("wait_duration_selected_by_model_is_not_twenty")
    deadline = interaction.wait_deadline
    if deadline is None:
        raise AssertionError("explicit_wait_not_armed_in_pipeline")
    armed_at = deadline - 20
    confirmation_end = capture.last_audio_at
    texts_before = len(capture.spoken)
    await asyncio.sleep(max(0, 12 - (time.monotonic() - confirmation_end)))
    if len(capture.spoken) != texts_before or interaction.wait_deadline != deadline:
        raise AssertionError("wait_did_not_suppress_ordinary_idle")
    voice_return = time.monotonic()
    if voice_return >= deadline:
        raise AssertionError("wait_expired_before_planned_voice_return")
    confirmation_seconds = confirmation_end - armed_at
    silence_seconds = voice_return - confirmation_end
    if confirmation_seconds < 0 or silence_seconds < 12:
        raise AssertionError("wait_timing_did_not_match_declared_window")
    audio_before, errors_before = len(capture.audio), capture.error_count
    await task.queue_frame(
        TranscriptionFrame(
            text="Voltei. Obrigado por esperar. Pode responder brevemente.",
            user_id="rehearsal-caller",
            timestamp=str(time.time()),
        )
    )
    await _settled(capture, audio_before, errors_before=errors_before)
    if interaction.wait_deadline is not None:
        raise AssertionError("transcription_did_not_resume_explicit_wait")
    _pass(
        capture,
        store,
        scope,
        "provider_wait_resume",
        duration_seconds=20,
        armed_at=armed_at,
        confirmation_end=confirmation_end,
        voice_return=voice_return,
        confirmation_seconds=confirmation_seconds,
        silence_seconds=silence_seconds,
        silence_after_confirmation_seconds=silence_seconds,
        margin_to_deadline_seconds=deadline - voice_return,
        timing_clock="monotonic",
        resumed_before_deadline=True,
        ordinary_idle_suppressed=True,
        resume_boundary="injected_final_transcription",
        stt_recovery_proof=False,
    )


async def _dtmf(task: Any, capture: Capture, store: Any, scope: Any, serializer: Any) -> None:
    capture.start_case("provider_dtmf")
    _select_case(store, scope, "V3.D", layer="providers")
    await _turn(
        task,
        capture,
        "Vou digitar um código. Assim que terminar com cerquilha, "
        "repita os algarismos individualmente, preservando os zeros iniciais.",
    )
    requests_before, texts_before = len(capture.requests), len(capture.spoken)
    audio_before, errors_before = len(capture.audio), capture.error_count
    for digit in "007#":
        frame = await serializer.deserialize(
            json.dumps(
                {
                    "event": "dtmf",
                    "streamSid": "MZrehearsal",
                    "dtmf": {"digit": digit},
                }
            )
        )
        if frame is None:
            raise AssertionError("valid_dtmf_was_not_deserialized")
        await task.queue_frame(frame)
    await _settled(capture, audio_before, errors_before=errors_before)
    if len(capture.requests) != requests_before + 1 or "007#" not in json.dumps(
        capture.requests[-1]["messages"]
    ):
        raise AssertionError("dtmf_missing_or_generated_more_than_once")
    spoken = " ".join(capture.spoken[texts_before:])
    words = _plain_compact(spoken)
    if not ("007" in words or (words.count("zero") >= 2 and "sete" in words)):
        raise AssertionError("provider_dtmf_echo_lost_leading_zeroes")
    _pass(
        capture,
        store,
        scope,
        "provider_dtmf",
        raw="007#",
        consumed_context=True,
        exactly_one_generation=True,
        spoken=spoken,
        spoken_echoed_leading_zeroes=True,
        stimulus_boundary="real_twilio_deserializer",
    )


def task_title(scope: Any) -> str:
    return f"ensaio-autonomo-{scope.run_id[-8:]}"


def _reconciliation_read(
    capture: Capture,
    deliveries: list[dict[str, Any]],
    uncertain: dict[str, Any],
    title: str,
) -> dict[str, Any] | None:
    write_index = next(
        index
        for index, row in enumerate(deliveries)
        if row.get("tool_call_id") == uncertain["tool_call_id"]
    )
    reads = [
        row
        for row in deliveries[write_index + 1 :]
        if row.get("function_name") == "get_pending_tasks"
    ]
    if not reads:
        return None
    read = reads[-1]
    result = _consumed_tool_result(capture, read)
    tasks = result.get("tasks", [])
    matching = [task for task in tasks if isinstance(task, dict) and task.get("title") == title]
    if result.get("success") is not True or len(matching) != 1:
        raise AssertionError("reconciliation_read_did_not_return_exact_task_once")
    # A real LLM request saw the uncertainty before selecting this read. Merely
    # receiving a result after the write (e.g. parallel calls) does not prove it.
    saw_uncertainty_before_read = any(
        any(
            message.get("role") == "tool"
            and message.get("tool_call_id") == uncertain["tool_call_id"]
            for message in request["messages"]
        )
        and not any(
            call.get("id") == read["tool_call_id"]
            for message in request["messages"]
            for call in message.get("tool_calls", []) or []
        )
        for request in capture.requests
    )
    if not saw_uncertainty_before_read:
        raise AssertionError("reconciliation_read_was_not_selected_after_uncertainty")
    return {"read_tool_call_id": read["tool_call_id"], "result": result, "matching_tasks": matching}


async def _uncertain_commit(task: Any, capture: Capture, store: Any, scope: Any) -> None:
    capture.start_case("provider_uncertain_commit")
    _select_case(store, scope, "V2.4", layer="providers")
    store.arm_case(scope.call_sid, "V2.4", "create_task", "commit_then_exception")
    before = len(_deliveries(store, scope))
    title = task_title(scope)
    spoken = await _turn(
        task,
        capture,
        f"Crie no cadastro de teste uma tarefa com o título exato "
        f"{title}, para 2027-05-01T15:00:00-03:00. Esta é a confirmação de criação.",
    )
    delivered = _tool(store, scope, "create_task", before)
    result = _consumed_tool_result(capture, delivered)
    rows = [row for row in store.read_tasks(scope) if row.get("title") == title]
    attempts = [
        row
        for row in _deliveries(store, scope)[before:]
        if row.get("function_name") == "create_task"
    ]
    if len(rows) != 1 or len(attempts) != 1:
        raise AssertionError("uncertain_commit_effect_or_attempt_not_unique")
    try:
        actual_due = datetime.fromisoformat(rows[0]["due_at"])
    except (TypeError, ValueError) as exc:
        raise AssertionError("uncertain_commit_due_at_missing_or_invalid") from exc
    if actual_due != datetime.fromisoformat("2027-05-01T15:00:00-03:00"):
        raise AssertionError("uncertain_commit_changed_fixed_due_at")
    if (
        result.get("error") != "tool_execution_uncertain"
        or result.get("uncertain") is not True
        or result.get("retryable") is not False
    ):
        raise AssertionError("canonical_uncertainty_not_delivered")
    reconciliation = _reconciliation_read(
        capture, _deliveries(store, scope)[before:], delivered, title
    )
    words = _plain(spoken)
    compact_words = _plain_compact(spoken)
    communicated_uncertainty = any(
        marker in words
        for marker in (
            "nao consegui",
            "nao posso confirmar",
            "incert",
            "verificar",
            "confirmar se",
            "pode ter",
        )
    ) or any(marker in compact_words for marker in ("incert", "verificar"))
    if not communicated_uncertainty and reconciliation is None:
        raise AssertionError("provider_claimed_completion_without_reconciliation")
    _pass(
        capture,
        store,
        scope,
        "provider_uncertain_commit",
        one_effect=True,
        one_attempt=True,
        canonical_uncertainty=True,
        retryable=False,
        independent_readback=rows,
        spoken_uncertainty=communicated_uncertainty,
        evidence_based_confirmation=reconciliation is not None,
        spoken=spoken,
    )
    capture.start_case("provider_uncertain_reconciliation")
    spontaneous = reconciliation is not None
    if reconciliation is None:
        spoken = await _turn(
            task,
            capture,
            "Consulte o estado dessa tarefa no cadastro de teste, "
            "sem recriar nem alterar a tarefa.",
        )
        reconciliation = _reconciliation_read(
            capture, _deliveries(store, scope)[before:], delivered, title
        )
    if reconciliation is None:
        raise AssertionError("selected_llm_did_not_reconcile_uncertain_task_by_read")
    attempts = [
        row
        for row in _deliveries(store, scope)[before:]
        if row.get("function_name") == "create_task"
    ]
    rows_after = [row for row in store.read_tasks(scope) if row.get("title") == title]
    if len(attempts) != 1 or rows_after != rows:
        raise AssertionError("reconciliation_repeated_or_changed_uncertain_write")
    _pass(
        capture,
        store,
        scope,
        "provider_uncertain_reconciliation",
        selected_read_tool="get_pending_tasks",
        selection_saw_uncertainty=True,
        actual_context_readback=True,
        one_effect=True,
        no_repeat_write=True,
        uncertainty_tool_call_id=delivered["tool_call_id"],
        spontaneous=spontaneous,
        independent_readback=rows_after,
        spoken=spoken,
        **reconciliation,
    )


async def run_fresh_readback(task: Any, capture: Capture, store: Any, scope: Any) -> None:
    capture.start_case("provider_new_session_readback")
    _select_case(store, scope, "V3.R", layer="providers_readback")
    title = task_title(scope)
    rows_before = store.read_tasks(scope)
    spoken = await _turn(
        task,
        capture,
        f"Consulte as tarefas pendentes no cadastro de teste "
        f"e informe o estado de {title}. Não crie nem altere tarefas.",
    )
    delivered = _tool(store, scope, "get_pending_tasks", 0)
    result = _consumed_tool_result(capture, delivered)
    messages = capture.requests[0]["messages"]
    if sum(item.get("role") == "user" for item in messages) != 1 or any(
        item.get("role") in {"assistant", "tool"} for item in messages
    ):
        raise AssertionError("fresh_session_inherited_old_user_messages")
    if any(row.get("function_name") == "create_task" for row in _deliveries(store, scope)):
        raise AssertionError("readback_session_recreated_task")
    rows_after = store.read_tasks(scope)
    matching = [row for row in rows_after if row.get("title") == title]
    if len(matching) != 1 or rows_before != rows_after:
        raise AssertionError("new_session_readback_changed_persistence")
    if result.get("success") is not True or title not in json.dumps(result, ensure_ascii=False):
        raise AssertionError("persisted_task_absent_from_consumed_tool_context")
    if "pendente" not in _plain_compact(spoken):
        raise AssertionError("fresh_session_answer_did_not_confirm_pending_task")
    _pass(
        capture,
        store,
        scope,
        "provider_new_session_readback",
        no_inherited_messages=True,
        no_new_write=True,
        independent_readback=matching,
        spoken=spoken,
        session_id=capture.instances["session_id"],
    )
