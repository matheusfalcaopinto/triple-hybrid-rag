"""Semantic boundary planning for hierarchical chunk construction.

The planner produces text spans and metadata only. It deliberately avoids the
legacy ``SemanticChunk`` storage shape so ingestion can keep using
``ParentChunk`` and ``ChildChunk`` unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from triple_hybrid_rag.config import RAGConfig

SEMANTIC_BOUNDARY_STRATEGY_VERSION = "boundary_planner_v1"


class BoundaryUnitType(Enum):
    """Structure-aware text unit categories used by the boundary planner."""

    TEXT = "text"
    SENTENCE = "sentence"
    HEADING = "heading"
    LIST = "list"
    CODE = "code"
    TABLE = "table"
    QUOTE = "quote"


@dataclass(frozen=True)
class BoundaryUnit:
    """A structure-aware unit of source text."""

    text: str
    unit_type: BoundaryUnitType
    boundary_reason: str
    fallback_split_used: bool = False


@dataclass(frozen=True)
class PlannedChunk:
    """A planned chunk represented as text plus boundary metadata."""

    text: str
    boundary_reason: str
    fallback_split_used: bool = False
    metadata: dict[str, object] = field(default_factory=dict)


class SemanticBoundaryPlanner:
    """Plan semantic-aware text chunk boundaries under hard token caps."""

    _CODE_BLOCK_PATTERN: re.Pattern[str] = re.compile(r"```[\s\S]*?```", re.MULTILINE)
    _SENTENCE_PATTERN: re.Pattern[str] = re.compile(
        r"[^.!?。！？]+(?:[.!?。！？]+|$)", re.MULTILINE
    )

    def __init__(
        self,
        config: RAGConfig,
        token_counter: Callable[[str], int],
        token_splitter: Callable[[str, int, int], list[str]],
    ):
        self.config: RAGConfig = config
        self.token_counter: Callable[[str], int] = token_counter
        self.token_splitter: Callable[[str, int, int], list[str]] = token_splitter

    def plan(self, text: str, target_tokens: int, max_tokens: int) -> list[PlannedChunk]:
        """Plan chunks for ``text`` without exceeding ``max_tokens``.

        Args:
            text: Source text to split.
            target_tokens: Preferred token count for fallback token splitting.
            max_tokens: Hard maximum token count for every planned chunk.

        Returns:
            Planned chunks with semantic boundary metadata.
        """
        if not text or not text.strip():
            return []

        hard_max_tokens = min(max_tokens, self.config.rag_semantic_chunking_max_tokens)
        units = self._parse_units(text, target_tokens, hard_max_tokens)
        return self._pack_units(units, hard_max_tokens)

    def _parse_units(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
    ) -> list[BoundaryUnit]:
        units: list[BoundaryUnit] = []
        for block_text, unit_type in self._iter_blocks(text):
            block_text = block_text.strip()
            if not block_text:
                continue
            if unit_type == BoundaryUnitType.TEXT:
                units.extend(self._split_text_block(block_text, target_tokens, max_tokens))
            elif self.token_counter(block_text) > max_tokens:
                units.extend(
                    self._split_oversized_unit(block_text, unit_type, target_tokens, max_tokens)
                )
            else:
                units.append(
                    BoundaryUnit(
                        text=block_text,
                        unit_type=unit_type,
                        boundary_reason=unit_type.value,
                    )
                )
        return units

    def _iter_blocks(self, text: str) -> list[tuple[str, BoundaryUnitType]]:
        blocks: list[tuple[str, BoundaryUnitType]] = []
        cursor = 0
        for match in self._CODE_BLOCK_PATTERN.finditer(text):
            if match.start() > cursor:
                blocks.extend(self._iter_non_code_blocks(text[cursor : match.start()]))
            unit_type = (
                BoundaryUnitType.CODE
                if self.config.rag_semantic_chunking_preserve_code_blocks
                else BoundaryUnitType.TEXT
            )
            blocks.append((match.group(0), unit_type))
            cursor = match.end()
        if cursor < len(text):
            blocks.extend(self._iter_non_code_blocks(text[cursor:]))
        return blocks

    def _iter_non_code_blocks(self, text: str) -> list[tuple[str, BoundaryUnitType]]:
        blocks: list[tuple[str, BoundaryUnitType]] = []
        paragraphs = re.split(r"\n\s*\n", text)
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            blocks.extend(self._classify_paragraph(paragraph))
        return blocks

    def _classify_paragraph(self, paragraph: str) -> list[tuple[str, BoundaryUnitType]]:
        lines = paragraph.splitlines()
        if self._is_heading(paragraph):
            return [(paragraph, BoundaryUnitType.HEADING)]
        if self.config.rag_semantic_chunking_preserve_tables and self._is_table(lines):
            return [(paragraph, BoundaryUnitType.TABLE)]
        if self._is_list(lines):
            return [(paragraph, BoundaryUnitType.LIST)]
        if self._is_quote(lines):
            return [(paragraph, BoundaryUnitType.QUOTE)]
        return [(paragraph, BoundaryUnitType.TEXT)]

    def _split_text_block(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
    ) -> list[BoundaryUnit]:
        if not self.config.rag_semantic_chunking_sentence_boundary_required:
            return [
                BoundaryUnit(
                    text=text, unit_type=BoundaryUnitType.TEXT, boundary_reason="text_block"
                )
            ]

        sentences = [match.group(0).strip() for match in self._SENTENCE_PATTERN.finditer(text)]
        sentences = [sentence for sentence in sentences if sentence]
        if len(sentences) <= 1:
            if self.token_counter(text) <= max_tokens:
                return [
                    BoundaryUnit(
                        text=text, unit_type=BoundaryUnitType.TEXT, boundary_reason="text_block"
                    )
                ]
            return self._split_oversized_unit(
                text, BoundaryUnitType.TEXT, target_tokens, max_tokens
            )

        units: list[BoundaryUnit] = []
        for sentence in sentences:
            if self.token_counter(sentence) > max_tokens:
                units.extend(
                    self._split_oversized_unit(
                        sentence, BoundaryUnitType.SENTENCE, target_tokens, max_tokens
                    )
                )
            else:
                units.append(
                    BoundaryUnit(
                        text=sentence,
                        unit_type=BoundaryUnitType.SENTENCE,
                        boundary_reason="sentence_boundary",
                    )
                )
        return units

    def _split_oversized_unit(
        self,
        text: str,
        unit_type: BoundaryUnitType,
        target_tokens: int,
        max_tokens: int,
    ) -> list[BoundaryUnit]:
        split_target = min(max(1, target_tokens), max_tokens)
        return [
            BoundaryUnit(
                text=chunk.strip(),
                unit_type=unit_type,
                boundary_reason=f"{unit_type.value}_overlong_fallback",
                fallback_split_used=True,
            )
            for chunk in self.token_splitter(text, split_target, max_tokens)
            if chunk.strip()
        ]

    def _pack_units(self, units: list[BoundaryUnit], max_tokens: int) -> list[PlannedChunk]:
        chunks: list[PlannedChunk] = []
        current_units: list[BoundaryUnit] = []
        current_reason = "semantic_boundary"
        min_tokens = min(self.config.rag_semantic_chunking_min_tokens, max_tokens)

        for unit in units:
            if not current_units:
                current_units.append(unit)
                current_reason = unit.boundary_reason
                continue

            candidate = self._join_units([*current_units, unit])
            current_text = self._join_units(current_units)
            starts_new_section = unit.unit_type in {
                BoundaryUnitType.HEADING,
                BoundaryUnitType.CODE,
                BoundaryUnitType.TABLE,
                BoundaryUnitType.LIST,
            }
            should_split = self.token_counter(candidate) > max_tokens
            should_split = should_split or (
                starts_new_section and self.token_counter(current_text) >= min_tokens
            )

            if should_split:
                chunks.append(self._units_to_chunk(current_units, current_reason))
                current_units = [unit]
                current_reason = unit.boundary_reason
            else:
                current_units.append(unit)
                if unit.boundary_reason != "sentence_boundary":
                    current_reason = unit.boundary_reason

        if current_units:
            chunks.append(self._units_to_chunk(current_units, current_reason))

        return chunks

    def _units_to_chunk(self, units: list[BoundaryUnit], reason: str) -> PlannedChunk:
        text = self._join_units(units)
        fallback_split_used = any(unit.fallback_split_used for unit in units)
        unit_types = sorted({unit.unit_type.value for unit in units})
        return PlannedChunk(
            text=text,
            boundary_reason=reason,
            fallback_split_used=fallback_split_used,
            metadata={"semantic_boundary_unit_types": unit_types},
        )

    def _join_units(self, units: list[BoundaryUnit]) -> str:
        parts: list[str] = []
        for unit in units:
            separator = "\n\n" if unit.unit_type in self._block_unit_types() else " "
            if parts and separator == " " and parts[-1].endswith("\n"):
                parts.append(unit.text)
            elif parts:
                parts.append(f"{separator}{unit.text}")
            else:
                parts.append(unit.text)
        return "".join(parts).strip()

    def _block_unit_types(self) -> set[BoundaryUnitType]:
        return {
            BoundaryUnitType.HEADING,
            BoundaryUnitType.LIST,
            BoundaryUnitType.CODE,
            BoundaryUnitType.TABLE,
            BoundaryUnitType.QUOTE,
        }

    def _is_heading(self, text: str) -> bool:
        stripped = text.strip()
        return bool(
            re.match(r"^#{1,6}\s+.+$", stripped)
            or re.match(r"^[A-Z][A-Z\s\d:.-]{3,}$", stripped)
            or re.match(r"^(Chapter|Section|Part)\s+\d+", stripped, re.IGNORECASE)
        )

    def _is_table(self, lines: list[str]) -> bool:
        table_lines = 0
        for line in lines:
            stripped = line.strip()
            if re.match(r"^\|.*\|$", stripped) or re.match(r"^[-|:\s]+$", stripped):
                table_lines += 1
        return len(lines) >= 2 and table_lines >= max(2, len(lines) // 2)

    def _is_list(self, lines: list[str]) -> bool:
        list_lines = sum(1 for line in lines if re.match(r"^\s*(?:[-*+]\s+|\d+\.\s+)", line))
        return bool(lines) and list_lines >= max(1, len(lines) // 2)

    def _is_quote(self, lines: list[str]) -> bool:
        return bool(lines) and all(line.strip().startswith(">") for line in lines if line.strip())
