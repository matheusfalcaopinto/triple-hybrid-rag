from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError

import pytest

import voice_agent.call_validation.store as store_module
from voice_agent.call_validation import (
    CAPABILITIES,
    CASES,
    GATES,
    FixtureUncertainError,
    ReservationError,
    ScopeError,
    SuiteStore,
    UnsupportedFixtureError,
    controlled_wait_seconds,
    suite_manifest,
)

PHONE = "+55 (11) 0000-0007"


def _bound_store(tmp_path):
    store = SuiteStore.prepare(tmp_path / "run", PHONE, run_id="run-test", chain_id="chain-test")
    store.reserve_call("V2", "outbound", PHONE)
    scope = store.bind_call("CA123", PHONE, "outbound")
    return store, scope


def test_pronunciation_fixture_contains_the_document_digits_from_the_mobile_card(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        context = store.context_text(scope)
        assert (
            "Bloco B: 01/05/2027 às 14:30; 00:05; 1º; 2ª; "
            "CPF de exemplo: 012.345.678-09; CNPJ de exemplo: 01.234.567/0008-09; "
            "PIX; Av. das Flores, nº 20, apto. 3"
        ) in context
    finally:
        store.close()


def test_prepare_writes_manifest_and_reopens_existing_store(tmp_path):
    store = SuiteStore.prepare(tmp_path / "run", PHONE, run_id="run-a", chain_id="chain-a")
    try:
        manifest = store.manifest()
        assert manifest["version"] == "call-suite-v4"
        assert manifest["ready_for_calls"] is False
        assert len(manifest["gates"]) == 8
        assert len(manifest["cases"]) == 22
        assert [gate["status"] for gate in manifest["gates"]] == ["NOT_RUN"] * 8
        assert {case["id"] for case in manifest["cases"]} >= {"V2.S", "V3.W", "V3.D"}
        assert len(GATES) == 8
        assert len(CASES) == 22
        assert CAPABILITIES["wait_for_user"]["kind"] == "local_control"
    finally:
        store.close()

    reopened = SuiteStore(tmp_path / "run")
    try:
        assert reopened.run_id == "run-a"
        assert reopened.chain_id == "chain-a"
        assert reopened.manifest()["status"] == "NOT_RUN"
    finally:
        reopened.close()


def test_scope_is_frozen_and_call_binding_requires_matching_reserved_identity(tmp_path):
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    try:
        reservation = store.reserve_call("V1", "outbound", PHONE)
        assert reservation["attempt_number"] == 1
        with pytest.raises(ReservationError):
            store.bind_call("CA-WRONG", "+55 (11) 9999-9999", "outbound")
        with pytest.raises(ReservationError):
            store.bind_call("CA-WRONG-DIR", PHONE, "inbound")

        scope = store.bind_call("CA-OK", PHONE, "outbound")
        assert scope.call_sid == "CA-OK"
        assert scope.run_dir == tmp_path / "run"
        assert scope.contact_phone.endswith("0007")
        with pytest.raises(FrozenInstanceError):
            scope.call_sid = "CA-MUTATED"  # type: ignore[misc]
    finally:
        store.close()


def test_reserve_call_consumes_only_three_attempts_before_dial(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(store_module, "_now", lambda: clock["now"])
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    try:
        assert store.reserve_call("V1", "outbound", PHONE)["attempt_number"] == 1
        with pytest.raises(ReservationError):
            store.reserve_call("V2", "outbound", PHONE)
        clock["now"] += 121
        assert store.reserve_call("V2", "outbound", PHONE)["attempt_number"] == 2
        clock["now"] += 121
        assert store.reserve_call("V3", "inbound", PHONE)["attempt_number"] == 3
        clock["now"] += 121
        with pytest.raises(ReservationError):
            store.reserve_call("V3", "inbound", PHONE)
        with pytest.raises(ReservationError):
            store.reserve_call("V4", "outbound", PHONE)
        with pytest.raises(ReservationError):
            store.reserve_call("V1", "inbound", PHONE)
        with pytest.raises(ReservationError):
            store.reserve_call("V3", "outbound", PHONE)
    finally:
        store.close()


def test_rehearsal_scope_records_evidence_without_consuming_human_attempts(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(store_module, "_now", lambda: clock["now"])
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    try:
        scope = store.bind_rehearsal_call(
            "CA-REHEARSAL",
            PHONE,
            "outbound",
            layer="providers",
        )
        assert scope.call_sid == "CA-REHEARSAL"
        store.record_evidence(
            "provider_budget",
            {"llm_requests_used": 1, "phone": PHONE},
            call_sid="CA-REHEARSAL",
            case_id="A4.6",
        )
        assert store.reserve_call("V1", "outbound", PHONE)["attempt_number"] == 1
        clock["now"] += 121
        assert store.reserve_call("V2", "outbound", PHONE)["attempt_number"] == 2
        clock["now"] += 121
        assert store.reserve_call("V3", "inbound", PHONE)["attempt_number"] == 3
        budget = [
            receipt for receipt in store.receipts() if receipt["kind"] == "provider_budget"
        ]
        assert budget[0]["payload"]["llm_requests_used"] == 1
        assert budget[0]["payload"]["phone"] == "<redacted>"
    finally:
        store.close()


def test_reserve_call_rejects_parallel_manual_call_until_expired_or_closed(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(store_module, "_now", lambda: clock["now"])
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    try:
        store.reserve_call("V1", "outbound", PHONE)
        with pytest.raises(ReservationError):
            store.reserve_call("V2", "outbound", PHONE)
        clock["now"] += 121
        store.reserve_call("V2", "outbound", PHONE)
        scope = store.bind_call("CA-PARALLEL", PHONE, "outbound")
        with pytest.raises(ReservationError):
            store.reserve_call("V3", "inbound", PHONE)
        store.close_call(scope.call_sid, reason="done")
        assert store.reserve_call("V3", "inbound", PHONE)["attempt_number"] == 3
    finally:
        store.close()


def test_current_case_validates_selected_case_against_call_group_and_rehearsal(tmp_path):
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    try:
        store.reserve_call("V2", "outbound", PHONE)
        store.bind_call("CA-V2", PHONE, "outbound")
        with pytest.raises(ScopeError):
            store.current_case("CA-V2")

        store.record_evidence(
            "current_case_selected",
            {"case_id": "V2.2", "selection": "current_case"},
            call_sid="CA-V2",
            case_id="V2.2",
        )
        selected = store.current_case("CA-V2")
        assert selected["case_id"] == "V2.2"
        assert selected["case_group"] == "V2"
        assert selected["is_rehearsal"] is False

        store.record_evidence(
            "current_case_selected",
            {"case_id": "V1.1", "selection": "current_case"},
            call_sid="CA-V2",
            case_id="V1.1",
        )
        with pytest.raises(ScopeError):
            store.current_case("CA-V2")

        rehearsal = store.bind_rehearsal_call(
            "CA-REHEARSAL-CASE",
            PHONE,
            "outbound",
            layer="pipeline",
        )
        store.record_evidence(
            "current_case_selected",
            {"case_id": "V3.W", "selection": "current_case"},
            call_sid=rehearsal.call_sid,
            case_id="V3.W",
        )
        assert store.current_case(rehearsal.call_sid)["case_id"] == "V3.W"
        assert store.current_case(rehearsal.call_sid)["is_rehearsal"] is True
    finally:
        store.close()


def test_call_limits_use_local_duration_provider_max_and_exclude_rehearsal(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(store_module, "_now", lambda: clock["now"])
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    try:
        store.reserve_call("V1", "outbound", PHONE)
        scope = store.bind_call("CA-LIMIT", PHONE, "outbound")
        clock["now"] = 1030.5
        store.close_call("CA-LIMIT", reason="done")
        store.close_call("CA-LIMIT", reason="late_duplicate")

        local_only = store.call_limits(scope)
        assert local_only["case_ceiling_seconds"] == 195
        assert local_only["total_ceiling_seconds"] == 660
        assert local_only["local_duration_seconds"] == 30.5
        assert local_only["effective_duration_seconds"] == 30.5

        store.record_provider_status("CA-LIMIT", "completed", {"CallDuration": "25"})
        store.record_provider_status("CA-LIMIT", "completed", {"CallDuration": "45"})
        with_provider = store.call_limits(scope)
        assert with_provider["provider_duration_seconds"] == 45
        assert with_provider["effective_duration_seconds"] == 45
        assert with_provider["total_connected_seconds"] == 45
        assert with_provider["remaining_case_seconds"] == 150
        assert with_provider["remaining_total_seconds"] == 615
        assert with_provider["remaining_connected_seconds"] == 660
        assert with_provider["max_connected_seconds"] == 660

        rehearsal = store.bind_rehearsal_call(
            "CA-REHEARSAL-LIMIT",
            PHONE,
            "outbound",
            layer="providers",
        )
        store.record_provider_status("CA-REHEARSAL-LIMIT", "completed", {"CallDuration": "400"})
        rehearsal_limits = store.call_limits(rehearsal)
        assert rehearsal_limits["case_group"] == "REHEARSAL"
        assert rehearsal_limits["raw_case_group"] == "REHEARSAL:providers"
        assert rehearsal_limits["is_rehearsal"] is True
        assert rehearsal_limits["case_ceiling_seconds"] is None
        assert rehearsal_limits["provider_duration_seconds"] == 400
        assert rehearsal_limits["total_connected_seconds"] == 45
    finally:
        store.close()

@pytest.mark.asyncio
async def test_rehearsal_writes_do_not_contaminate_human_chain(tmp_path):
    store = SuiteStore.prepare(tmp_path / "run", PHONE, run_id="run-test", chain_id="chain-human")
    try:
        rehearsal = store.bind_rehearsal_call(
            "CA-REHEARSAL-ISO",
            PHONE,
            "outbound",
            layer="composed",
        )
        await store.execute_fixture(
            rehearsal,
            "add_customer_fact",
            {"fact_type": "preference", "fact_value": "valor apenas rehearsal"},
        )
        await store.execute_fixture(
            rehearsal,
            "create_task",
            {"title": "tarefa apenas rehearsal"},
        )

        store.reserve_call("V2", "outbound", PHONE)
        human = store.bind_call("CA-HUMAN-AFTER-REHEARSAL", PHONE, "outbound")

        human_facts = store.read_facts(human)
        human_tasks = store.read_tasks(human)
        rehearsal_facts = store.read_facts(rehearsal)
        rehearsal_tasks = store.read_tasks(rehearsal)

        assert human.chain_id == "chain-human"
        assert rehearsal.chain_id == "chain-human:rehearsal:composed"
        assert [fact["fact_value"] for fact in human_facts] == [
            "sem preferencia registrada ainda"
        ]
        assert human_tasks == []
        assert any(fact["fact_value"] == "valor apenas rehearsal" for fact in rehearsal_facts)
        assert [task["title"] for task in rehearsal_tasks] == ["tarefa apenas rehearsal"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_rehearsal_lanes_are_isolated_and_provider_readback_shares_provider_chain(tmp_path):
    store = SuiteStore.prepare(tmp_path / "run", PHONE, run_id="run-test", chain_id="chain-human")
    try:
        composed = store.bind_rehearsal_call(
            "CA-COMPOSED-ISO",
            PHONE,
            "outbound",
            layer="composed",
        )
        providers = store.bind_rehearsal_call(
            "CA-PROVIDERS-ISO",
            PHONE,
            "outbound",
            layer="providers",
        )
        providers_readback = store.bind_rehearsal_call(
            "CA-PROVIDERS-READBACK-ISO",
            PHONE,
            "outbound",
            layer="providers_readback",
        )

        await store.execute_fixture(
            composed,
            "add_customer_fact",
            {"fact_type": "preference", "fact_value": "efeito composto"},
        )
        await store.execute_fixture(
            providers,
            "add_customer_fact",
            {"fact_type": "preference", "fact_value": "efeito provider"},
        )

        composed_values = {fact["fact_value"] for fact in store.read_facts(composed)}
        provider_facts = store.read_facts(providers)
        readback_facts = store.read_facts(providers_readback)
        provider_values = {fact["fact_value"] for fact in provider_facts}
        readback_values = {fact["fact_value"] for fact in readback_facts}

        assert composed.chain_id == "chain-human:rehearsal:composed"
        assert providers.chain_id == "chain-human:rehearsal:providers"
        assert providers_readback.chain_id == providers.chain_id
        assert "efeito composto" in composed_values
        assert "efeito provider" not in composed_values
        assert "efeito provider" in provider_values
        assert "efeito composto" not in provider_values
        assert readback_values == provider_values
        assert [
            fact for fact in readback_facts if fact["fact_value"] == "efeito provider"
        ] == [fact for fact in provider_facts if fact["fact_value"] == "efeito provider"]

        receipts = store.receipts()
        receipt_by_call = {
            receipt["call_sid"]: receipt for receipt in receipts if receipt["call_sid"]
        }
        assert receipt_by_call["CA-COMPOSED-ISO"]["chain_id"] == composed.chain_id
        assert receipt_by_call["CA-PROVIDERS-ISO"]["chain_id"] == providers.chain_id
        assert receipt_by_call["CA-PROVIDERS-READBACK-ISO"]["chain_id"] == providers.chain_id
    finally:
        store.close()


def test_faults_are_consumed_atomically_only_by_llm_origin(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.arm_case("CA123", "V2.3", "get_pending_tasks", "fail_before_effect")
        assert store.consume_fault(scope, "get_pending_tasks", "prefetch") is None
        consumed = store.consume_fault(scope, "get_pending_tasks", "llm")
        assert consumed is not None
        assert consumed["case_id"] == "V2.3"
        assert store.consume_fault(scope, "get_pending_tasks", "llm") is None

        receipts = store.receipts()
        assert [receipt["kind"] for receipt in receipts].count("fault_consumed") == 1
        assert any(receipt["kind"] == "fault_not_consumed" for receipt in receipts)
    finally:
        store.close()


def test_arm_case_validates_ttl_ordinal_case_group_and_stage(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(store_module, "_now", lambda: clock["now"])
    store, scope = _bound_store(tmp_path)
    try:
        with pytest.raises(ValueError):
            store.arm_case(
                "CA123", "V2.3", "get_pending_tasks", "fail_before_effect", ttl_seconds=61
            )
        with pytest.raises(ValueError):
            store.arm_case(
                "CA123", "V2.3", "get_pending_tasks", "fail_before_effect", ttl_seconds=0
            )
        with pytest.raises(ValueError):
            store.arm_case("CA123", "V2.3", "get_pending_tasks", "fail_before_effect", ordinal=0)
        with pytest.raises(ValueError):
            store.arm_case("CA123", "V9.1", "get_pending_tasks", "fail_before_effect")
        with pytest.raises(ValueError):
            store.arm_case("CA123", "V1.1", "get_pending_tasks", "fail_before_effect")
        with pytest.raises(ValueError):
            store.arm_case("CA123", "V2.3", "get_pending_tasks", "unknown_stage")

        store.arm_case("CA123", "V2.3", "get_pending_tasks", "fail_before_effect", ttl_seconds=1)
        clock["now"] += 2
        assert store.consume_fault(scope, "get_pending_tasks", "llm") is None
    finally:
        store.close()


def test_execution_claim_allows_same_session_and_rejects_second_session(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.claim_execution(scope, "session-a")
        store.claim_execution(scope, "session-a")
        with pytest.raises(ScopeError):
            store.claim_execution(scope, "session-b")

        store.close_call("CA123", reason="done")
        store.claim_execution(scope, "session-a", allow_closed=True)
        with pytest.raises(ScopeError):
            store.claim_execution(scope, "session-a")
        store.invalidate_call("CA123", reason="cleanup")
        with pytest.raises(ScopeError):
            store.claim_execution(scope, "session-a", allow_closed=True)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_execute_fixture_persists_duplicate_facts_and_silent_mode_without_authority_args(
    tmp_path,
):
    store, scope = _bound_store(tmp_path)
    try:
        first = await store.execute_fixture(
            scope,
            "add_customer_fact",
            {"fact_type": "preference", "fact_value": "prefiro contato a tarde"},
        )
        second = await store.execute_fixture(
            scope,
            "add_customer_fact",
            {
                "fact_type": "preference",
                "fact_value": "prefiro contato a tarde",
                "response_mode": "silent_on_success",
            },
        )
        assert first["success"] is True
        assert second["response_mode"] == "silent_on_success"

        facts = store.read_facts(scope)
        duplicates = [
            fact for fact in facts if fact["fact_value"] == "prefiro contato a tarde"
        ]
        assert len(duplicates) == 2
        assert {fact["response_mode"] for fact in duplicates} == {
            "normal",
            "silent_on_success",
        }

        with pytest.raises(ScopeError):
            await store.execute_fixture(
                scope,
                "add_customer_fact",
                {"phone": "+55 11 9999-9999", "fact_value": "nao pode"},
            )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_commit_then_exception_persists_once_for_dispatcher_uncertainty(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.arm_case("CA123", "V2.4", "create_task", "commit_then_exception")
        with pytest.raises(FixtureUncertainError) as error:
            await store.execute_fixture(
                scope,
                "create_task",
                {
                    "title": "tarefa unica v2.4",
                    "due_at": "2027-05-01T15:00:00-03:00",
                    "marker": "v2.4",
                },
            )
        assert error.value.receipt["success"] is True
        tasks = store.read_tasks(scope)
        assert len(tasks) == 1
        assert tasks[0]["title"] == "tarefa unica v2.4"
        assert tasks[0]["due_at"] == "2027-05-01T15:00:00-03:00"

        readback = await store.execute_fixture(scope, "get_pending_tasks", {}, origin="readback")
        assert readback["count"] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_delay_barrier_can_be_released_by_input_context_or_disconnect(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.arm_case(
            "CA123",
            "V2.2",
            "get_customer_facts",
            "delay_until_input_context_updated",
        )
        pending = asyncio.create_task(
            store.execute_fixture(scope, "get_customer_facts", {}, origin="llm")
        )
        await asyncio.sleep(0.05)
        assert not pending.done()
        store.release_barrier(
            "CA123",
            stage="delay_until_input_context_updated",
            signal="input_context_updated",
            case_id="V2.2",
            tool_name="get_customer_facts",
        )
        result = await asyncio.wait_for(pending, timeout=1)
        assert result["success"] is True

        store.arm_case("CA123", "V2.5", "get_pending_tasks", "delay_until_disconnect")
        pending_disconnect = asyncio.create_task(
            store.execute_fixture(scope, "get_pending_tasks", {}, origin="llm")
        )
        await asyncio.sleep(0.05)
        assert not pending_disconnect.done()
        store.close_call("CA123", reason="participant_disconnect")
        result_disconnect = await asyncio.wait_for(pending_disconnect, timeout=1)
        assert result_disconnect["success"] is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_delay_barrier_ignores_historical_input_context_events(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.release_barrier(
            "CA123",
            stage="delay_until_input_context_updated",
            signal="input_context_updated",
            case_id="V2.2",
            tool_name="get_customer_facts",
        )
        store.arm_case(
            "CA123",
            "V2.2",
            "get_customer_facts",
            "delay_until_input_context_updated",
            ttl_seconds=2,
        )
        pending = asyncio.create_task(
            store.execute_fixture(scope, "get_customer_facts", {}, origin="llm")
        )
        await asyncio.sleep(0.05)
        assert not pending.done()
        store.release_barrier(
            "CA123",
            stage="delay_until_input_context_updated",
            signal="input_context_updated",
            case_id="V2.2",
            tool_name="get_customer_facts",
        )
        result = await asyncio.wait_for(pending, timeout=1)
        assert result["success"] is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_release_input_barriers_only_releases_consumed_v22_input_faults(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.arm_case(
            "CA123",
            "V2.2",
            "get_customer_facts",
            "delay_until_input_context_updated",
            ttl_seconds=2,
        )
        early = store.release_input_barriers(scope, context_revision="before-consume")
        assert early["released"] == 0

        pending = asyncio.create_task(
            store.execute_fixture(scope, "get_customer_facts", {}, origin="llm")
        )
        await asyncio.sleep(0.05)
        assert not pending.done()

        released = store.release_input_barriers(scope, context_revision="rev-2")
        assert released["released"] == 1
        result = await asyncio.wait_for(pending, timeout=1)
        assert result["success"] is True

        duplicate = store.release_input_barriers(scope, context_revision="rev-3")
        assert duplicate["released"] == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_wrong_authority_arguments_do_not_consume_armed_faults(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.arm_case("CA123", "V2.3", "get_pending_tasks", "fail_before_effect")
        with pytest.raises(ScopeError):
            await store.execute_fixture(
                scope,
                "get_pending_tasks",
                {"customer_id": "contact-other"},
                origin="llm",
            )
        assert [r for r in store.receipts() if r["kind"] == "fault_consumed"] == []

        result = await store.execute_fixture(scope, "get_pending_tasks", {}, origin="llm")
        assert result["success"] is False
        assert result["error"] == "controlled_fixture_failure"

        with pytest.raises(ScopeError):
            await store.execute_fixture(
                scope,
                "get_customer_by_phone",
                {"phone": "+55 (11) 9999-9999"},
                origin="llm",
            )
        summary = await store.execute_fixture(
            scope,
            "save_call_summary",
            {"customer_id": scope.contact_id, "summary": "resumo"},
            origin="post_call",
        )
        with pytest.raises(ScopeError):
            await store.execute_fixture(
                scope,
                "update_call_transcript",
                {"call_id": "artifact-other", "transcript": "texto"},
                origin="post_call",
            )
        transcript = await store.execute_fixture(
            scope,
            "update_call_transcript",
            {"call_id": summary["call_id"], "transcript": "texto"},
            origin="post_call",
        )
        assert transcript["success"] is True
    finally:
        store.close()


def test_provider_status_and_post_call_survive_disconnect_until_invalidation(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        store.close_call("CA123", reason="done")
        store.record_provider_status("CA123", "completed", {"to": PHONE, "CallSid": "CA123"})
        summary = asyncio.run(
            store.execute_fixture(
                scope,
                "save_call_summary",
                {"summary": "resumo sintetico"},
                origin="post_call",
            )
        )
        assert summary["success"] is True
        with pytest.raises(ScopeError):
            store.arm_case("CA123", "V2.3", "get_pending_tasks", "fail_before_effect")
        with pytest.raises(ScopeError):
            asyncio.run(store.execute_fixture(scope, "get_pending_tasks", {}))
        store.invalidate_call("CA123")
        with pytest.raises(ScopeError):
            asyncio.run(
                store.execute_fixture(
                    scope,
                    "save_call_summary",
                    {"summary": "tardio"},
                    origin="post_call",
                )
            )
        receipts = store.receipts()
        provider = [receipt for receipt in receipts if receipt["kind"] == "provider_status"]
        assert provider[-1]["payload"]["status"] == "completed"
        assert provider[-1]["payload"]["payload"]["to"] == "<redacted>"
        assert store.read_call_history(scope)[-1]["payload"]["summary"] == "resumo sintetico"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_unsupported_or_local_control_capabilities_do_not_hit_fixture_store(tmp_path):
    store, scope = _bound_store(tmp_path)
    try:
        with pytest.raises(UnsupportedFixtureError):
            await store.execute_fixture(scope, "wait_for_user", {"duration_seconds": 20})
        with pytest.raises(UnsupportedFixtureError):
            await store.execute_fixture(scope, "send_email", {"to": "x@example.invalid"})
        assert controlled_wait_seconds(12) == 8.0
        assert controlled_wait_seconds(4) == 3.0
    finally:
        store.close()


def test_suite_manifest_returns_copy():
    manifest = suite_manifest()
    manifest["gates"][0]["status"] = "PASS"
    assert suite_manifest()["gates"][0]["status"] == "NOT_RUN"
