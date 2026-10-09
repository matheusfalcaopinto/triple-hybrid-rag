"""Pure contextual decisions for candidate call input handling."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

MAX_INPUT_CHARS: Final = 8192
MAX_INPUT_SEGMENTS: Final = 256
_NON_ALNUM: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_QUOTED_TEXT: Final[re.Pattern[str]] = re.compile(r'''"[^\"]*"|'[^']*'|“[^”]*”|‘[^’]*’|«[^»]*»''')
_COMMAND_WORDS: Final = r"(?:pare|parar|espere|espera)"
_COMMAND_WORD: Final[re.Pattern[str]] = re.compile(rf"\b{_COMMAND_WORDS}\b")
_MENTIONED_COMMAND: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:a palavra|o verbo|o comando|disse|falou|escreveu|mencionou)\s+{_COMMAND_WORDS}\b"
)
_NEGATED_COMMAND: Final[re.Pattern[str]] = re.compile(
    rf"""
    \b(?:nao|nunca|jamais)\s+{_COMMAND_WORDS}\b
    (?:\s+(?:agora|de\s+falar|por\s+favor|um\s+pouco))?
    """,
    re.VERBOSE,
)
_STOP_COMMAND: Final[re.Pattern[str]] = re.compile(
    r"""
    ^
    (?:(?:obrigado|obrigada|uh|aham|ok)\s+)?
    (?:(?:por\s+favor|voce\s+pode|pode|poderia)\s+)?
    (?:pare|parar)(?:\s+(?:agora|de\s+falar|por\s+favor))?
    $
    """,
    re.VERBOSE,
)
_WAIT_COMMAND: Final[re.Pattern[str]] = re.compile(
    r"""
    ^
    (?:(?:obrigado|obrigada|uh|aham|ok)\s+)?
    (?:(?:por\s+favor|voce\s+pode|pode|poderia)\s+)?
    (?:espere|espera)(?:\s+(?:agora|por\s+favor|um\s+pouco))?
    $
    """,
    re.VERBOSE,
)
_NOISE_MARKER: Final[re.Pattern[str]] = re.compile(
    r"""
    \s*
    (?:
        \[(?:noise|ru[ií]do|tosse|inaud[ií]vel)\]
        |
        \((?:noise|ru[ií]do|tosse|inaud[ií]vel)\)
    )
    \s*
    """,
    re.IGNORECASE | re.VERBOSE,
)
_ACKNOWLEDGMENTS: Final = frozenset(
    {"aham", "uhum", "hum", "hmm", "mmhm", "mmhmm", "uhhuh", "sim", "nao"}
)
_OPEN_ENDINGS: Final = frozenset(
    {
        "a",
        "as",
        "com",
        "da",
        "das",
        "de",
        "do",
        "dos",
        "e",
        "em",
        "mas",
        "na",
        "no",
        "o",
        "os",
        "para",
        "por",
        "pra",
        "que",
        "sobre",
        "um",
        "uma",
    }
)


class InputIntent(StrEnum):
    """Closed set of candidate input outcomes from the S2 policy."""

    ACCOMPANIMENT = "accompaniment"
    ANSWER = "answer"
    STOP = "stop"
    WAIT = "wait"
    NEW_REQUEST = "new_request"
    AMBIGUOUS = "ambiguous"
    NOISE = "noise"


class InputDecisionReason(StrEnum):
    """Stable reason codes that explain a contextual policy outcome."""

    EXPLICIT_STOP_COMMAND = "explicit_stop_command"
    EXPLICIT_WAIT_COMMAND = "explicit_wait_command"
    ANSWER_TO_PENDING_QUESTION = "answer_to_pending_question"
    ACKNOWLEDGMENT_DURING_EXPLANATION = "acknowledgment_during_explanation"
    NEGATED_COMMAND = "negated_command"
    QUOTED_COMMAND = "quoted_command"
    MENTIONED_COMMAND = "mentioned_command"
    UNRESOLVED_ACKNOWLEDGMENT = "unresolved_acknowledgment"
    NO_PLAUSIBLE_TRANSCRIPT = "no_plausible_transcript"
    INCOMPLETE_FRAGMENT = "incomplete_fragment"
    UNRESOLVED_SHORT_INPUT = "unresolved_short_input"
    SUBSTANTIVE_INPUT = "substantive_input"
    INPUT_BUFFER_OVERFLOW = "input_buffer_overflow"


@dataclass(frozen=True, slots=True)
class InputPolicyContext:
    """Relevant output and question state for classifying one logical input."""

    bot_is_speaking: bool = False
    last_bot_utterance: str = ""
    answer_accepted: bool = False

    @property
    def awaiting_answer(self) -> bool:
        """Whether the latest completed bot utterance is an unanswered question."""
        return self.last_bot_utterance.rstrip().endswith("?") and not self.answer_accepted


@dataclass(frozen=True, slots=True)
class InputPolicyResult:
    """Decision with untouched input and a machine-readable explanation."""

    intent: InputIntent
    raw_input: str
    reason: InputDecisionReason


def classify_call_input(raw_input: str, context: InputPolicyContext) -> InputPolicyResult:
    """Classify complete accumulated speech without mutating input or context."""
    normalized = _normalize(raw_input)
    if not normalized or _NOISE_MARKER.fullmatch(raw_input):
        return InputPolicyResult(
            InputIntent.NOISE,
            raw_input,
            InputDecisionReason.NO_PLAUSIBLE_TRANSCRIPT,
        )

    negated_command = _NEGATED_COMMAND.search(normalized)
    if negated_command is not None and not normalized[negated_command.end() :].strip():
        intent = InputIntent.ACCOMPANIMENT if context.bot_is_speaking else InputIntent.AMBIGUOUS
        return InputPolicyResult(intent, raw_input, InputDecisionReason.NEGATED_COMMAND)

    if any(
        _COMMAND_WORD.search(_normalize(quoted.group()))
        for quoted in _QUOTED_TEXT.finditer(raw_input)
    ):
        return InputPolicyResult(
            InputIntent.AMBIGUOUS,
            raw_input,
            InputDecisionReason.QUOTED_COMMAND,
        )

    if _MENTIONED_COMMAND.search(normalized):
        return InputPolicyResult(
            InputIntent.AMBIGUOUS,
            raw_input,
            InputDecisionReason.MENTIONED_COMMAND,
        )

    if _STOP_COMMAND.fullmatch(normalized):
        return InputPolicyResult(
            InputIntent.STOP,
            raw_input,
            InputDecisionReason.EXPLICIT_STOP_COMMAND,
        )
    if _WAIT_COMMAND.fullmatch(normalized):
        return InputPolicyResult(
            InputIntent.WAIT,
            raw_input,
            InputDecisionReason.EXPLICIT_WAIT_COMMAND,
        )

    tokens = normalized.split()
    if normalized in _ACKNOWLEDGMENTS:
        if context.awaiting_answer:
            return InputPolicyResult(
                InputIntent.ANSWER,
                raw_input,
                InputDecisionReason.ANSWER_TO_PENDING_QUESTION,
            )
        if context.bot_is_speaking:
            return InputPolicyResult(
                InputIntent.ACCOMPANIMENT,
                raw_input,
                InputDecisionReason.ACKNOWLEDGMENT_DURING_EXPLANATION,
            )
        return InputPolicyResult(
            InputIntent.AMBIGUOUS,
            raw_input,
            InputDecisionReason.UNRESOLVED_ACKNOWLEDGMENT,
        )

    if tokens[-1] in _OPEN_ENDINGS:
        return InputPolicyResult(
            InputIntent.AMBIGUOUS,
            raw_input,
            InputDecisionReason.INCOMPLETE_FRAGMENT,
        )

    if context.awaiting_answer and len(tokens) <= 2:
        return InputPolicyResult(
            InputIntent.ANSWER,
            raw_input,
            InputDecisionReason.ANSWER_TO_PENDING_QUESTION,
        )

    if len(tokens) == 1:
        return InputPolicyResult(
            InputIntent.AMBIGUOUS,
            raw_input,
            InputDecisionReason.UNRESOLVED_SHORT_INPUT,
        )

    return InputPolicyResult(
        InputIntent.NEW_REQUEST,
        raw_input,
        InputDecisionReason.SUBSTANTIVE_INPUT,
    )


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    return _NON_ALNUM.sub(" ", ascii_text).strip()
