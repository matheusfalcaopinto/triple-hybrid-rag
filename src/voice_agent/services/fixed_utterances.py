from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class FixedUtteranceId(StrEnum):
    IDLE_WARNING = "idle_warning"
    IDLE_GOODBYE = "idle_goodbye"
    EMPTY_RESPONSE = "empty_response"
    CLARIFICATION = "clarification"


@dataclass(frozen=True, slots=True)
class FixedUtterance:
    id: FixedUtteranceId
    text: str


FIXED_UTTERANCES: Final = (
    FixedUtterance(FixedUtteranceId.IDLE_WARNING, "Você ainda está aí? Posso ajudar em algo mais?"),
    FixedUtterance(
        FixedUtteranceId.IDLE_GOODBYE,
        "Como não recebi resposta, vou encerrar a ligação. Até logo!",
    ),
    FixedUtterance(
        FixedUtteranceId.EMPTY_RESPONSE,
        "Desculpe, não consegui formular uma resposta. Pode repetir ou reformular, por favor?",
    ),
    FixedUtterance(FixedUtteranceId.CLARIFICATION, "Não entendi bem. Pode repetir?"),
)
