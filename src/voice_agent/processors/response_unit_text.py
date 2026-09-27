from __future__ import annotations

from dataclasses import dataclass
from typing import NewType

ResponseUnitIndex = NewType("ResponseUnitIndex", int)

_CLOSERS = frozenset("\"'”’)]}")
_ABBREVIATIONS = frozenset({
    "dr.", "dra.", "sr.", "sra.", "srta.", "prof.", "profa.", "etc.", "e.g.", "i.e.",
})


@dataclass(frozen=True, slots=True)
class ResponseUnit:
    """One exact, indexed text slice; unsafe long units remain ordinary speech."""

    index: ResponseUnitIndex
    character_start: int
    character_end: int
    text: str
    repeatable: bool


def completed_text_units(
    text: str, cursor: int, *, final: bool,
) -> tuple[tuple[tuple[int, int], ...], int]:
    """Return safe sentence/clause offsets and the first unconsumed character."""
    offsets: list[tuple[int, int]] = []
    start = cursor
    index = cursor
    while index < len(text):
        boundary = _boundary_end(text, index, final=final)
        if boundary is None:
            index += 1
            continue
        offsets.append((start, boundary))
        start = boundary
        index = boundary
    if final and start < len(text):
        offsets.append((start, len(text)))
        start = len(text)
    return tuple(offsets), start


def _boundary_end(text: str, index: int, *, final: bool) -> int | None:
    character = text[index]
    if character not in ".!?;。؟":
        return None
    if character == "." and _is_nonterminal_period(text, index):
        return None

    end = index + 1
    while end < len(text) and text[end] in _CLOSERS:
        end += 1
    if end == len(text):
        return end if final else None
    if not text[end].isspace():
        return None
    while end < len(text) and text[end].isspace():
        end += 1
    return end


def _is_nonterminal_period(text: str, index: int) -> bool:
    end = index + 1
    while end < len(text) and text[end] in _CLOSERS:
        end += 1
    if end < len(text) and not text[end].isspace():
        return True
    start = index
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    token = text[start : index + 1].casefold()
    letters = token.rstrip(".")
    return (
        token in _ABBREVIATIONS
        or (len(letters) == 1 and letters.isalpha())
        or _is_initialism(token)
    )


def _is_initialism(token: str) -> bool:
    parts = token.rstrip(".").split(".")
    return len(parts) > 1 and all(len(part) == 1 for part in parts)
