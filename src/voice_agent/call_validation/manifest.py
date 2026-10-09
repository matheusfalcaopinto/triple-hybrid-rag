"""Static manifest for the v4 manual-call suite."""

from __future__ import annotations

from typing import Any

MANIFEST_VERSION = "call-suite-v4"

GATE_EVIDENCE = {
    "A4.0": ("profile_captured", "effective_catalog", "effective_prompt", "effective_timers"),
    "A4.1": ("controlled_dispatcher", "isolated_data", "single_use_faults", "independent_readback"),
    "A4.2": ("silent_b_schema", "silent_b_context", "mixed_batch_policy", "idle_after_silent"),
    "A4.3": ("wait_control", "wait_resume_voice", "wait_resume_key", "idle_legacy_documented"),
    "A4.4": ("serializer_stream", "dtmf_buffer", "dtmf_context", "dtmf_limits"),
    "A4.5": ("pending_read_correction", "canonical_uncertain", "fresh_session_readback"),
    "A4.6": ("selected_stt", "selected_llm", "selected_tts", "fault_recovery"),
    "A4.7": ("causal_receipts", "outbound_route", "inbound_route", "terminal_status_contract"),
}

GATE_DEPENDENCIES = {
    "A4.0": (),
    "A4.1": ("A4.0",),
    "A4.2": ("A4.1",),
    "A4.3": ("A4.1",),
    "A4.4": ("A4.3",),
    "A4.5": ("A4.1", "A4.2"),
    "A4.6": ("A4.0", "A4.1", "A4.2", "A4.3", "A4.4", "A4.5"),
    "A4.7": ("A4.0", "A4.6"),
}

CALLS = {
    "V1": {"direction": "outbound", "target_seconds": 150, "max_seconds": 195},
    "V2": {"direction": "outbound", "target_seconds": 180, "max_seconds": 240},
    "V3": {"direction": "inbound", "target_seconds": 180, "max_seconds": 225},
}

LIMITS = {
    "max_call_attempts": 3,
    "target_connected_seconds": 510,
    "max_connected_seconds": 660,
    "no_useful_audio_seconds": 20,
    "reservation_ttl_seconds": 120,
    "arm_ttl_seconds": 60,
    "barrier_watchdog_seconds": 8,
    "barrier_requires_below_effective_tool_timeout": True,
    "provider_rehearsal_max_llm_requests": 60,
    "provider_rehearsal_max_seconds": 600,
    "automatic_retry_for_approval": False,
}

CASE_FAULTS = {
    "V2.2": {"tool": "get_customer_facts", "stage": "delay_until_input_context_updated"},
    "V2.3": {"tool": "get_pending_tasks", "stage": "fail_before_effect"},
    "V2.4": {"tool": "create_task", "stage": "commit_then_exception"},
    "V2.5": {"tool": "get_pending_tasks", "stage": "delay_until_disconnect"},
}

GATES: tuple[dict[str, Any], ...] = (
    {
        "id": "A4.0",
        "title": "perfil efetivo",
        "gaps": ("G05", "G08"),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.1",
        "title": "fixtures na voz",
        "gaps": ("G04", "G05", "G06"),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.2",
        "title": "modos de conclusao",
        "gaps": ("G03", "G07"),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.3",
        "title": "espera e idle",
        "gaps": ("G01", "G02", "G07"),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.4",
        "title": "DTMF",
        "gaps": ("G02", "G07"),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.5",
        "title": "concorrencia e estado",
        "gaps": ("G04", "G05", "G06"),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.6",
        "title": "audio e recuperacao",
        "gaps": ("G08",),
        "status": "NOT_RUN",
    },
    {
        "id": "A4.7",
        "title": "evidencias e transporte",
        "gaps": ("G07", "G09"),
        "status": "NOT_RUN",
    },
)

CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "V1.1",
        "call": "V1",
        "title": "abertura e tratamento neutro",
        "stimulus": "Pode me chamar de Alex, sem senhor ou senhora. Quero so conversar.",
        "evidence": ("audio_bidirecional", "tratamento_neutro"),
        "history": ("C1.1", "R1.1"),
        "status": "NOT_RUN",
    },
    {
        "id": "V1.2",
        "call": "V1",
        "title": "pronuncia bloco A",
        "stimulus": "Leia o bloco A da ficha de teste.",
        "evidence": ("tts_text", "audio", "transcript"),
        "history": ("C1.3", "R1.3", "T2"),
        "status": "NOT_RUN",
    },
    {
        "id": "V1.3",
        "call": "V1",
        "title": "pronuncia bloco B",
        "stimulus": "Agora leia o bloco B.",
        "evidence": ("tts_text", "audio", "transcript"),
        "history": ("C1.4", "R1.4", "T2"),
        "status": "NOT_RUN",
    },
    {
        "id": "V1.4",
        "call": "V1",
        "title": "pronuncia bloco C",
        "stimulus": "Leia o bloco C, por partes.",
        "evidence": ("tts_text", "audio", "transcript"),
        "history": ("C1.5", "R1.5", "T2"),
        "status": "NOT_RUN",
    },
    {
        "id": "V1.5",
        "call": "V1",
        "title": "interrupcao durante fala",
        "stimulus": "Pare. Quero falar de musica.",
        "evidence": ("barge_in", "tts_stop", "next_answer"),
        "history": ("C2.2", "R1.7"),
        "status": "NOT_RUN",
    },
    {
        "id": "V1.6",
        "call": "V1",
        "title": "backchannel",
        "stimulus": "aham",
        "evidence": ("turn_policy", "audio"),
        "history": ("C2.3", "R1.8"),
        "status": "NOT_RUN",
    },
    {
        "id": "V1.7",
        "call": "V1",
        "title": "desligamento humano durante TTS",
        "stimulus": "participante desliga enquanto ouve a fala",
        "evidence": ("provider_status", "local_cleanup"),
        "history": ("C2.9", "R1.9"),
        "status": "NOT_RUN",
    },
    {
        "id": "V2.1",
        "call": "V2",
        "title": "leitura escrita normal e repeticao sem duplicar",
        "stimulus": (
            "Consulte minha preferencia no cadastro de teste. Depois anote: "
            "prefiro contato a tarde."
        ),
        "evidence": ("readback", "one_write", "repeat_without_write"),
        "history": ("C3.1", "C3.2", "C3.3", "R2.4", "R2.5", "T6"),
        "status": "NOT_RUN",
    },
    {
        "id": "V2.S",
        "call": "V2",
        "title": "silent B",
        "stimulus": "Registre silenciosamente no cadastro de teste: meu hobby e jardinagem.",
        "evidence": ("mode_receipt", "no_continuation", "later_memory"),
        "history": ("C3.6", "T7", "M4"),
        "status": "NOT_RUN",
    },
    {
        "id": "V2.2",
        "call": "V2",
        "title": "consulta pendente incorpora correcao",
        "stimulus": (
            "Consulte minha preferência novamente. Durante a consulta pendente: "
            "Corrigindo: só me diga a preferência, sem explicar o cadastro."
        ),
        "evidence": ("input_during_tool", "context_revision", "final_answer"),
        "history": ("C3.7", "R2.10", "M3"),
        "status": "NOT_RUN",
    },
    {
        "id": "V2.3",
        "call": "V2",
        "title": "falha de ferramenta e recuperacao",
        "stimulus": "Consulte as tarefas de teste. Após a falha: Então calcule sete vezes oito.",
        "evidence": ("controlled_failure", "next_turn_recovery"),
        "history": ("C4.1", "C4.2", "T8", "E2"),
        "status": "NOT_RUN",
    },
    {
        "id": "V2.4",
        "call": "V2",
        "title": "tarefa persistida com retorno incerto",
        "stimulus": "Crie a tarefa de teste com o titulo unico para 2027-05-01T15:00:00-03:00.",
        "evidence": ("one_effect", "canonical_uncertainty", "independent_readback"),
        "history": ("C4.3", "R2.9"),
        "status": "NOT_RUN",
    },
    {
        "id": "V2.5",
        "call": "V2",
        "title": "desligamento durante consulta pendente",
        "stimulus": "Confira essa tarefa mais uma vez.",
        "evidence": ("tool_pending_at_disconnect", "no_late_speech"),
        "history": ("C4.4", "R2.10"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.1",
        "call": "V3",
        "title": "inbound nova sessao",
        "stimulus": "participante liga para o numero preparado",
        "evidence": ("inbound_route", "same_contact", "new_session"),
        "history": ("C2.1", "C5.1", "R2.1", "R3.1"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.R",
        "call": "V3",
        "title": "recuperacao da V2 sem recriar",
        "stimulus": "Na ligacao anterior voce conferia minha tarefa de teste. Consulte o estado...",
        "evidence": ("persistent_readback", "no_new_write"),
        "history": ("C3.4", "C5.2", "C5.3", "R3.2", "R3.3", "T9"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.2",
        "call": "V3",
        "title": "pausa e correcao sem salvar",
        "stimulus": "So neste exercicio, sem salvar: prefiro terca... Corrigindo: sexta as quinze.",
        "evidence": ("turn_preservation", "no_persisted_change"),
        "history": ("C2.4", "C2.5", "R2.2", "R2.3", "T4"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.3",
        "call": "V3",
        "title": "calculo e continuacao",
        "stimulus": (
            "Calcule doze virgula cinco vezes oito. Certo. "
            "Agora uma curiosidade curta sobre a Lua."
        ),
        "evidence": ("calculator_receipt", "continuation"),
        "history": ("C1.6", "C1.7", "R1.6", "T1", "T3"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.W",
        "call": "V3",
        "title": "espera explicita",
        "stimulus": "Aguarde a duracao preenchida; vou consultar uma informacao.",
        "evidence": ("wait_armed", "voice_resumes_before_expiry", "idle_suspended"),
        "history": ("C2.6", "R2.6", "M5.1", "A4.3"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.D",
        "call": "V3",
        "title": "DTMF preservado ate o LLM",
        "stimulus": "Digitar 007# sem falar os digitos.",
        "evidence": ("dtmf_context", "generation_cause", "spoken_echo"),
        "history": ("C2.8", "R2.8", "M5.2", "A4.4"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.4",
        "call": "V3",
        "title": "idle comum retomado",
        "stimulus": "ficar quieto ate o primeiro aviso comum; responder Voltei.",
        "evidence": ("first_idle_warning", "resume"),
        "history": ("C1.8", "R3.4"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.5",
        "call": "V3",
        "title": "fala incompleta",
        "stimulus": "Quero agen... Quero apenas saber a hora atual.",
        "evidence": ("no_invented_booking", "recovery"),
        "history": ("C2.7", "R2.7", "T5"),
        "status": "NOT_RUN",
    },
    {
        "id": "V3.6",
        "call": "V3",
        "title": "readback final e encerramento pelo agente",
        "stimulus": "Repita o resultado da tarefa de teste e depois encerre a ligacao.",
        "evidence": ("readback_no_rewrite", "end_call", "provider_status"),
        "history": ("C1.8", "C3.8", "C5.4", "R3.4"),
        "status": "NOT_RUN",
    },
)

CAPABILITIES: dict[str, dict[str, Any]] = {
    "calculate": {
        "kind": "local_utility",
        "origins": ("llm",),
        "description": "Real deterministic calculator for V3.3; no external destination.",
    },
    "get_current_time": {
        "kind": "local_utility",
        "origins": ("llm",),
        "description": "Real local clock for V3.5; no external destination.",
    },
    "get_customer_by_phone": {
        "kind": "read",
        "origins": ("prefetch", "llm", "readback", "post_call"),
        "description": "Resolve the bound synthetic customer by the authorized phone.",
    },
    "get_customer_by_id": {
        "kind": "read",
        "origins": ("prefetch", "llm", "readback", "post_call"),
        "description": "Resolve the bound synthetic customer by the authorized contact id.",
    },
    "get_customer_facts": {
        "kind": "read",
        "origins": ("prefetch", "llm", "readback", "post_call"),
        "description": "Read synthetic customer facts for the bound call-test scope.",
    },
    "get_last_call": {
        "kind": "read",
        "origins": ("prefetch", "llm", "readback", "post_call"),
        "description": "Read the latest synthetic call artifact summary for the bound scope.",
    },
    "get_call_history": {
        "kind": "read",
        "origins": ("prefetch", "llm", "readback", "post_call"),
        "description": "Read synthetic call artifacts for the bound scope.",
    },
    "add_customer_fact": {
        "kind": "write",
        "origins": ("llm", "post_call"),
        "description": "Persist a synthetic fact. Supports response_mode control.",
        "response_modes": ("normal", "silent_on_success"),
    },
    "get_pending_tasks": {
        "kind": "read",
        "origins": ("prefetch", "llm", "readback", "post_call"),
        "description": "Read synthetic pending tasks for the bound call-test scope.",
    },
    "create_task": {
        "kind": "write",
        "origins": ("llm", "post_call"),
        "description": "Persist a synthetic task for the bound call-test scope.",
    },
    "save_call_summary": {
        "kind": "write",
        "origins": ("post_call",),
        "description": "Persist a synthetic post-call summary.",
    },
    "update_call_transcript": {
        "kind": "write",
        "origins": ("post_call",),
        "description": "Persist a synthetic transcript.",
    },
    "wait_for_user": {
        "kind": "local_control",
        "origins": ("llm",),
        "description": "Real pipeline control; not routed to SQLite fixture storage.",
        "schema": {"duration_seconds": {"type": "integer", "minimum": 1, "maximum": 120}},
    },
    "dtmf_input": {
        "kind": "local_control",
        "origins": ("transport",),
        "description": (
            "Real pipeline input; persisted as evidence only after the pipeline collects it."
        ),
    },
    "end_call": {
        "kind": "local_control",
        "origins": ("llm",),
        "description": "Real lifecycle control; not routed to SQLite fixture storage.",
    },
}

SUITE_MANIFEST: dict[str, Any] = {
    "version": MANIFEST_VERSION,
    "status": "NOT_RUN",
    "ready_for_calls": False,
    "gates": GATES,
    "cases": CASES,
    "capabilities": CAPABILITIES,
}


def suite_manifest() -> dict[str, Any]:
    """Return a deep-copyable static manifest shape for callers/tests."""

    return {
        "version": SUITE_MANIFEST["version"],
        "status": SUITE_MANIFEST["status"],
        "ready_for_calls": SUITE_MANIFEST["ready_for_calls"],
        "source_document": "docs/testing/manual-call-suite-v4.md",
        "gap_report": "docs/testing/reports/2026-09-22-call-suite-integration-gaps.md",
        "limits": dict(LIMITS),
        "calls": {name: dict(spec) for name, spec in CALLS.items()},
        "gates": [
            {**gate, "depends_on": GATE_DEPENDENCIES[gate["id"]],
             "required_evidence": GATE_EVIDENCE[gate["id"]]}
            for gate in GATES
        ],
        "cases": [
            {**case, "requires_gates": tuple(GATE_DEPENDENCIES),
             "depends_on_cases": ("V2.1", "V2.4") if case["id"] == "V3.R" else (),
             "fault": CASE_FAULTS.get(case["id"])}
            for case in CASES
        ],
        "capabilities": {name: dict(spec) for name, spec in CAPABILITIES.items()},
    }
