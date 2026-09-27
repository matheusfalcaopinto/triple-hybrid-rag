from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_same_token_context_pairs_and_fragmented_request() -> None:
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.types import ProcessFrameResult

    from voice_agent.processors.call_input_policy import (
        InputIntent,
        InputPolicyContext,
        classify_call_input,
    )
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    explanation = InputPolicyContext(
        bot_is_speaking=True,
        last_bot_utterance="Estou explicando os detalhes.",
    )
    pending_question = InputPolicyContext(
        last_bot_utterance="Você concorda com essa opção?",
    )

    during_explanation = classify_call_input("aham", explanation)
    after_question = classify_call_input("aham", pending_question)
    yes_answer = classify_call_input("sim", pending_question)
    no_answer = classify_call_input("não", pending_question)

    assert during_explanation.intent is InputIntent.ACCOMPANIMENT
    assert after_question.intent is InputIntent.ANSWER
    assert yes_answer.intent is InputIntent.ANSWER
    assert no_answer.intent is InputIntent.ANSWER

    strategy = CandidateCallInputUserTurnStartStrategy(lambda: explanation)
    first_fragment = await strategy.process_frame(TranscriptionFrame("Leia o ", "caller", ""))
    second_fragment = await strategy.process_frame(TranscriptionFrame("bloco C", "caller", ""))

    assert first_fragment is ProcessFrameResult.CONTINUE
    assert second_fragment is ProcessFrameResult.STOP
    assert strategy.last_decision is not None
    assert strategy.last_decision.intent is InputIntent.NEW_REQUEST
    assert strategy.last_decision.raw_input == "Leia o bloco C"


@pytest.mark.asyncio
async def test_short_yes_no_and_contextual_ack_are_admitted() -> None:
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.types import ProcessFrameResult

    from voice_agent.processors.call_input_policy import InputIntent, InputPolicyContext
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    pending_question = InputPolicyContext(last_bot_utterance="Você confirma essa escolha?")

    for raw_input in ("sim", "não", "aham"):
        strategy = CandidateCallInputUserTurnStartStrategy(lambda: pending_question)
        turn_result = await strategy.process_frame(TranscriptionFrame(raw_input, "caller", ""))

        assert turn_result is ProcessFrameResult.STOP
        assert strategy.last_decision is not None
        assert strategy.last_decision.intent is InputIntent.ANSWER
        assert strategy.last_decision.raw_input == raw_input


@pytest.mark.asyncio
async def test_negation_quotes_noise_and_ambiguous_ack_are_not_blind_stops() -> None:
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.types import ProcessFrameResult

    from voice_agent.processors.call_input_policy import (
        InputDecisionReason,
        InputIntent,
        InputPolicyContext,
        classify_call_input,
    )
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    cases = (
        ("não pare", InputIntent.AMBIGUOUS, InputDecisionReason.NEGATED_COMMAND),
        ("‘pare’", InputIntent.AMBIGUOUS, InputDecisionReason.QUOTED_COMMAND),
        ("parece", InputIntent.AMBIGUOUS, InputDecisionReason.UNRESOLVED_SHORT_INPUT),
        ("compare", InputIntent.AMBIGUOUS, InputDecisionReason.UNRESOLVED_SHORT_INPUT),
        ("[noise]", InputIntent.NOISE, InputDecisionReason.NO_PLAUSIBLE_TRANSCRIPT),
        ("aham", InputIntent.AMBIGUOUS, InputDecisionReason.UNRESOLVED_ACKNOWLEDGMENT),
    )

    for raw_input, expected_intent, expected_reason in cases:
        context = InputPolicyContext()
        result = classify_call_input(raw_input, context)

        assert result.intent is expected_intent
        assert result.reason is expected_reason
        assert result.raw_input == raw_input

        strategy = CandidateCallInputUserTurnStartStrategy(
            lambda policy_context=context: policy_context
        )
        turn_result = await strategy.process_frame(TranscriptionFrame(raw_input, "caller", ""))

        assert turn_result is ProcessFrameResult.CONTINUE
        assert strategy.last_decision == result


@pytest.mark.asyncio
async def test_acknowledgment_prefix_preserves_the_following_request() -> None:
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.types import ProcessFrameResult

    from voice_agent.processors.call_input_policy import InputIntent, InputPolicyContext
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    context = InputPolicyContext(
        bot_is_speaking=True,
        last_bot_utterance="Estou explicando os detalhes.",
    )
    strategy = CandidateCallInputUserTurnStartStrategy(lambda: context)

    acknowledgment = await strategy.process_frame(TranscriptionFrame("aham", "caller", ""))
    continued_request = await strategy.process_frame(
        TranscriptionFrame(", mas mude de assunto", "caller", "")
    )

    assert acknowledgment is ProcessFrameResult.CONTINUE
    assert continued_request is ProcessFrameResult.STOP
    assert strategy.last_decision is not None
    assert strategy.last_decision.intent is InputIntent.NEW_REQUEST
    assert strategy.last_decision.raw_input == "aham, mas mude de assunto"


@pytest.mark.asyncio
async def test_policy_preview_does_not_commit_strategy_state() -> None:
    from pipecat.frames.frames import TranscriptionFrame

    from voice_agent.processors.call_input_policy import InputIntent, InputPolicyContext
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    strategy = CandidateCallInputUserTurnStartStrategy(
        lambda: InputPolicyContext(bot_is_speaking=True),
    )
    frame = TranscriptionFrame("aham", "caller", "")

    preview = strategy.preview_decision(frame)

    assert preview.intent is InputIntent.ACCOMPANIMENT
    assert strategy.last_decision is None
    assert strategy._segments == []


@pytest.mark.asyncio
async def test_clear_stop_and_wait_commands_preempt_without_word_threshold() -> None:
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.types import ProcessFrameResult

    from voice_agent.processors.call_input_policy import (
        InputIntent,
        InputPolicyContext,
    )
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    context = InputPolicyContext(bot_is_speaking=True, last_bot_utterance="Uma explicação.")
    stop_strategy = CandidateCallInputUserTurnStartStrategy(lambda: context)
    wait_strategy = CandidateCallInputUserTurnStartStrategy(lambda: context)

    stop_result = await stop_strategy.process_frame(TranscriptionFrame("Pare", "caller", ""))
    wait_result = await wait_strategy.process_frame(TranscriptionFrame("Espere", "caller", ""))

    assert stop_result is ProcessFrameResult.STOP
    assert wait_result is ProcessFrameResult.STOP
    assert stop_strategy.last_decision is not None
    assert stop_strategy.last_decision.intent is InputIntent.STOP
    assert stop_strategy.last_decision.raw_input == "Pare"
    assert wait_strategy.last_decision is not None
    assert wait_strategy.last_decision.intent is InputIntent.WAIT
    assert wait_strategy.last_decision.raw_input == "Espere"


@pytest.mark.asyncio
async def test_candidate_input_buffer_overflow_abstains_but_still_accepts_clear_command() -> None:
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.types import ProcessFrameResult

    from voice_agent.processors.call_input_policy import (
        MAX_INPUT_CHARS,
        MAX_INPUT_SEGMENTS,
        InputDecisionReason,
        InputIntent,
        InputPolicyContext,
    )
    from voice_agent.processors.call_turn_start import CandidateCallInputUserTurnStartStrategy

    context = InputPolicyContext(bot_is_speaking=True)
    text_strategy = CandidateCallInputUserTurnStartStrategy(lambda: context)
    overlong_fragment = "x" * (MAX_INPUT_CHARS + 1)

    overflow_result = await text_strategy.process_frame(
        TranscriptionFrame(overlong_fragment, "caller", "")
    )

    assert overflow_result is ProcessFrameResult.CONTINUE
    assert text_strategy.last_decision is not None
    assert text_strategy.last_decision.intent is InputIntent.AMBIGUOUS
    assert text_strategy.last_decision.reason is InputDecisionReason.INPUT_BUFFER_OVERFLOW
    assert text_strategy.last_decision.raw_input == overlong_fragment

    segment_strategy = CandidateCallInputUserTurnStartStrategy(lambda: context)
    for _ in range(MAX_INPUT_SEGMENTS):
        segment_result = await segment_strategy.process_frame(TranscriptionFrame("x", "caller", ""))

        assert segment_result is ProcessFrameResult.CONTINUE

    segment_overflow = await segment_strategy.process_frame(
        TranscriptionFrame("x", "caller", "")
    )

    assert segment_overflow is ProcessFrameResult.CONTINUE
    assert segment_strategy.last_decision is not None
    assert segment_strategy.last_decision.reason is InputDecisionReason.INPUT_BUFFER_OVERFLOW

    explicit_stop = await segment_strategy.process_frame(TranscriptionFrame("Pare", "caller", ""))

    assert explicit_stop is ProcessFrameResult.STOP
    assert segment_strategy.last_decision is not None
    assert segment_strategy.last_decision.intent is InputIntent.STOP
