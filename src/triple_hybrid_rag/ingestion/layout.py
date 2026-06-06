"""Layout-aware ingestion artifact builder.

This module converts already-loaded page content into provenance-compatible page,
chunk, and evidence artifacts. It is intentionally local and deterministic: parser
escalation decisions never invoke managed OCR unless policy explicitly allows it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    EvidenceLink,
    PageArtifact,
    PageRange,
    SpanOffsets,
)
from triple_hybrid_rag.ingestion.loaders import LoadedDocument, PageContent


class LayoutUnitType(str, Enum):
    """Supported layout-derived unit types."""

    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    FIGURE = "figure"
    FORMULA = "formula"
    IMAGE = "image"
    PAGE_REGION = "page_region"
    OCR_SPAN = "ocr_span"


@dataclass(frozen=True)
class ParserEscalationConfig:
    """Local-first parser escalation policy."""

    confidence_threshold: float = 0.75
    allow_external_processing: bool = False
    local_fallback_parser: str = "local_vrag"
    managed_ocr_parser: str = "managed_ocr"


@dataclass(frozen=True)
class ParserEscalationDecision:
    """Decision for a page whose parser confidence has been evaluated."""

    page_number: int
    parser_confidence: float
    selected_parser: str
    action: str
    allow_external_processing: bool
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LayoutUnit:
    """Intermediate layout unit before provenance artifact conversion."""

    unit_id: str
    unit_type: LayoutUnitType
    page_number: int
    text: str
    source_span_id: str
    span_offsets: SpanOffsets
    bbox: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LayoutAwareIngestionResult:
    """Provenance-compatible artifacts produced from layout-aware ingestion."""

    page_artifacts: list[PageArtifact]
    chunk_artifacts: list[ChunkArtifact]
    evidence_links: list[EvidenceLink]
    parser_decisions: list[ParserEscalationDecision]
    layout_units: list[LayoutUnit]


class LayoutAwareIngestionBuilder:
    """Build layout-aware multimodal artifacts from loaded documents."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        escalation_config: ParserEscalationConfig | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.escalation_config = escalation_config or ParserEscalationConfig()

    def build(
        self,
        document: LoadedDocument,
        *,
        document_id: str,
        tenant_id: str,
        parser: str = "local_parser",
        ocr_engine: str = "local_vrag",
    ) -> LayoutAwareIngestionResult:
        """Create page, chunk, and evidence artifacts for a loaded document."""

        page_artifacts: list[PageArtifact] = []
        chunk_artifacts: list[ChunkArtifact] = []
        evidence_links: list[EvidenceLink] = []
        parser_decisions: list[ParserEscalationDecision] = []
        layout_units: list[LayoutUnit] = []

        for page in document.pages:
            page_units = self._units_for_page(document_id, page)
            page_layout = [self._unit_layout(unit) for unit in page_units]
            parser_confidence = self._parser_confidence(page)
            decision = self.resolve_parser_escalation(page.page_number, parser_confidence)
            parser_decisions.append(decision)

            page_artifact = PageArtifact(
                artifact_id=_stable_id(document_id, "page", str(page.page_number)),
                tenant_id=tenant_id,
                document_id=document_id,
                page_number=page.page_number,
                parser=parser,
                ocr_engine=ocr_engine,
                layout_json={"units": page_layout},
                ocr_confidence=_page_ocr_confidence(page),
                bbox_map={unit.source_span_id: unit.bbox for unit in page_units if unit.bbox},
                image_ref=_metadata_str(page, "image_ref"),
                metadata={
                    "parser_confidence": parser_confidence,
                    "parser_escalation": _decision_metadata(decision),
                    "source_unit_count": len(page_units),
                },
            )
            page_artifacts.append(page_artifact)

            for unit in page_units:
                chunk = self._chunk_for_unit(unit, document_id=document_id, tenant_id=tenant_id)
                evidence = self._evidence_for_chunk(unit, chunk, tenant_id=tenant_id)
                chunk.metadata["evidence_refs"] = [evidence.evidence_id]
                chunk.metadata["evidence_ids"] = [evidence.evidence_id]
                chunk_artifacts.append(chunk)
                evidence_links.append(evidence)
                layout_units.append(unit)

        return LayoutAwareIngestionResult(
            page_artifacts=page_artifacts,
            chunk_artifacts=chunk_artifacts,
            evidence_links=evidence_links,
            parser_decisions=parser_decisions,
            layout_units=layout_units,
        )

    def resolve_parser_escalation(
        self,
        page_number: int,
        parser_confidence: float | None,
    ) -> ParserEscalationDecision:
        """Choose local fallback or managed OCR according to explicit policy."""

        confidence = 0.0 if parser_confidence is None else parser_confidence
        if confidence >= self.escalation_config.confidence_threshold:
            return ParserEscalationDecision(
                page_number=page_number,
                parser_confidence=confidence,
                selected_parser="current",
                action="accept",
                allow_external_processing=self.escalation_config.allow_external_processing,
                reasons=["parser confidence meets threshold"],
            )

        if self.escalation_config.allow_external_processing:
            return ParserEscalationDecision(
                page_number=page_number,
                parser_confidence=confidence,
                selected_parser=self.escalation_config.managed_ocr_parser,
                action="managed_ocr",
                allow_external_processing=True,
                reasons=[
                    "parser confidence below threshold",
                    "external processing explicitly allowed",
                ],
            )

        return ParserEscalationDecision(
            page_number=page_number,
            parser_confidence=confidence,
            selected_parser=self.escalation_config.local_fallback_parser,
            action="local_fallback",
            allow_external_processing=False,
            reasons=["parser confidence below threshold", "external processing disabled"],
        )

    def _units_for_page(self, document_id: str, page: PageContent) -> list[LayoutUnit]:
        units: list[LayoutUnit] = []
        heading_path = _heading_path(page.text)
        if page.text.strip():
            units.append(
                self._unit(
                    document_id,
                    page,
                    LayoutUnitType.TEXT,
                    page.text.strip(),
                    0,
                    page.text.find(page.text.strip()),
                    heading_path=heading_path,
                )
            )
        for index, heading in enumerate(_metadata_sequence(page, "headings")):
            units.append(
                self._metadata_unit(
                    document_id, page, LayoutUnitType.HEADING, heading, index, heading_path
                )
            )
        for index, table in enumerate(page.tables):
            units.append(
                self._unit(
                    document_id,
                    page,
                    LayoutUnitType.TABLE,
                    table,
                    index,
                    _find_offset(page.text, table),
                    heading_path=heading_path,
                    metadata={"atomic": True, "table_format": "markdown"},
                )
            )
        for unit_type, key in (
            (LayoutUnitType.FIGURE, "figures"),
            (LayoutUnitType.FORMULA, "formulas"),
            (LayoutUnitType.IMAGE, "images"),
            (LayoutUnitType.PAGE_REGION, "regions"),
            (LayoutUnitType.OCR_SPAN, "ocr_spans"),
        ):
            for index, item in enumerate(_metadata_sequence(page, key)):
                units.append(
                    self._metadata_unit(document_id, page, unit_type, item, index, heading_path)
                )
        if page.has_images and page.image_data and not _metadata_sequence(page, "images"):
            units.append(
                self._unit(
                    document_id,
                    page,
                    LayoutUnitType.IMAGE,
                    _metadata_str(page, "image_alt_text") or "[Image]",
                    0,
                    None,
                    heading_path=heading_path,
                    metadata={"image_bytes_sha256": hashlib.sha256(page.image_data).hexdigest()},
                )
            )
        return units

    def _metadata_unit(
        self,
        document_id: str,
        page: PageContent,
        unit_type: LayoutUnitType,
        item: Any,
        index: int,
        heading_path: list[str],
    ) -> LayoutUnit:
        text = _item_text(item)
        metadata = _mapping_dict(item.get("metadata")) if isinstance(item, Mapping) else {}
        bbox = _mapping_dict(item.get("bbox")) if isinstance(item, Mapping) else {}
        return self._unit(
            document_id,
            page,
            unit_type,
            text,
            index,
            _item_char_start(item, page.text, text),
            heading_path=heading_path,
            bbox=bbox,
            metadata=metadata,
        )

    def _unit(
        self,
        document_id: str,
        page: PageContent,
        unit_type: LayoutUnitType,
        text: str,
        index: int,
        char_start: int | None,
        *,
        heading_path: list[str],
        bbox: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LayoutUnit:
        clean_text = text.strip() or f"[{unit_type.value}]"
        if char_start is None or char_start < 0:
            char_start = 0
        char_end = char_start + len(clean_text)
        source_span_id = _stable_id(
            document_id, "span", str(page.page_number), unit_type.value, str(index)
        )
        unit_id = _stable_id(
            document_id, "unit", str(page.page_number), unit_type.value, str(index), clean_text
        )
        unit_metadata = {
            "modality": _modality_for_unit(unit_type),
            "unit_type": unit_type.value,
            "source_span_id": source_span_id,
            "heading_path": heading_path,
        }
        unit_metadata.update(metadata or {})
        return LayoutUnit(
            unit_id=unit_id,
            unit_type=unit_type,
            page_number=page.page_number,
            text=clean_text,
            source_span_id=source_span_id,
            span_offsets=SpanOffsets(
                page_start=page.page_number,
                page_end=page.page_number,
                char_start=char_start,
                char_end=char_end,
            ),
            bbox=bbox or {},
            metadata=unit_metadata,
        )

    def _chunk_for_unit(
        self, unit: LayoutUnit, *, document_id: str, tenant_id: str
    ) -> ChunkArtifact:
        content_hash = hashlib.sha256(unit.text.encode("utf-8")).hexdigest()
        metadata = dict(unit.metadata)
        metadata.update(
            {
                "bbox": unit.bbox,
                "layout_unit_id": unit.unit_id,
                "retrieval_contract": "layout_aware_multimodal_v1",
            }
        )
        return ChunkArtifact(
            chunk_id=_stable_id(document_id, "chunk", unit.unit_id),
            document_id=document_id,
            tenant_id=tenant_id,
            page_range=PageRange(unit.page_number, unit.page_number),
            heading_path=list(unit.metadata.get("heading_path", [])),
            family=_family_for_unit(unit.unit_type),
            text=unit.text,
            span_offsets=unit.span_offsets,
            token_count=max(1, len(unit.text.split())),
            content_hash=content_hash,
            metadata=metadata,
        )

    def _evidence_for_chunk(
        self,
        unit: LayoutUnit,
        chunk: ChunkArtifact,
        *,
        tenant_id: str,
    ) -> EvidenceLink:
        evidence_id = _stable_id(chunk.document_id, "evidence", chunk.chunk_id, unit.source_span_id)
        return EvidenceLink(
            evidence_id=evidence_id,
            tenant_id=tenant_id,
            owner_type=ArtifactKind.CHUNK,
            owner_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            span_offsets=unit.span_offsets,
            weight=1.0,
            extractor_id="layout-aware-ingestion",
            model_id="deterministic-layout-parser",
            provider="local",
            provider_version="layout-v1",
            citation_label=f"p{unit.page_number}:{unit.source_span_id}",
            metadata={
                "modality": chunk.metadata["modality"],
                "unit_type": unit.unit_type.value,
                "source_span_id": unit.source_span_id,
                "bbox": unit.bbox,
            },
        )

    @staticmethod
    def _unit_layout(unit: LayoutUnit) -> dict[str, Any]:
        return {
            "unit_id": unit.unit_id,
            "unit_type": unit.unit_type.value,
            "modality": unit.metadata["modality"],
            "source_span_id": unit.source_span_id,
            "span_offsets": {
                "page_start": unit.span_offsets.page_start,
                "page_end": unit.span_offsets.page_end,
                "char_start": unit.span_offsets.char_start,
                "char_end": unit.span_offsets.char_end,
            },
            "bbox": unit.bbox,
        }

    @staticmethod
    def _parser_confidence(page: PageContent) -> float:
        value = _page_metadata(page).get("parser_confidence", _page_ocr_confidence(page))
        if value is None:
            return 1.0 if page.text.strip() else 0.0
        return float(value)


def _decision_metadata(decision: ParserEscalationDecision) -> dict[str, Any]:
    return {
        "page_number": decision.page_number,
        "parser_confidence": decision.parser_confidence,
        "selected_parser": decision.selected_parser,
        "action": decision.action,
        "allow_external_processing": decision.allow_external_processing,
        "reasons": decision.reasons,
    }


def _stable_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:20]
    return f"lay-{digest}"


def _heading_path(text: str) -> list[str]:
    headings = []
    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+)$", line.strip())
        if match:
            headings.append(match.group(1).strip())
    return headings


def _find_offset(text: str, needle: str) -> int | None:
    offset = text.find(needle)
    return offset if offset >= 0 else None


def _metadata_sequence(page: PageContent, key: str) -> list[Any]:
    value = _page_metadata(page).get(key, [])
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _metadata_str(page: PageContent, key: str) -> str | None:
    value = _page_metadata(page).get(key)
    return value if isinstance(value, str) and value else None


def _item_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        for key in ("text", "caption", "alt_text", "latex", "content"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return str(item)


def _item_char_start(item: Any, page_text: str, text: str) -> int | None:
    if isinstance(item, Mapping):
        value = item.get("char_start")
        if isinstance(value, int):
            return value
    return _find_offset(page_text, text)


def _page_metadata(page: PageContent) -> dict[str, Any]:
    metadata = getattr(page, "metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def _page_ocr_confidence(page: PageContent) -> float | None:
    value = getattr(page, "ocr_confidence", None)
    return float(value) if value is not None else None


def _mapping_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): item for key, item in value.items()}


def _modality_for_unit(unit_type: LayoutUnitType) -> str:
    if unit_type == LayoutUnitType.TABLE:
        return "table"
    if unit_type in {LayoutUnitType.FIGURE, LayoutUnitType.IMAGE}:
        return "image"
    if unit_type == LayoutUnitType.FORMULA:
        return "formula"
    if unit_type == LayoutUnitType.PAGE_REGION:
        return "page_region"
    if unit_type == LayoutUnitType.OCR_SPAN:
        return "ocr_span"
    return "text"


def _family_for_unit(unit_type: LayoutUnitType) -> ChunkFamily:
    families = {
        LayoutUnitType.TEXT: ChunkFamily.TEXT,
        LayoutUnitType.HEADING: ChunkFamily.HEADING,
        LayoutUnitType.TABLE: ChunkFamily.TABLE,
        LayoutUnitType.FIGURE: ChunkFamily.FIGURE,
        LayoutUnitType.FORMULA: ChunkFamily.FORMULA,
        LayoutUnitType.IMAGE: ChunkFamily.IMAGE,
        LayoutUnitType.PAGE_REGION: ChunkFamily.PAGE_REGION,
        LayoutUnitType.OCR_SPAN: ChunkFamily.OCR_SPAN,
    }
    return families[unit_type]


__all__ = [
    "LayoutAwareIngestionBuilder",
    "LayoutAwareIngestionResult",
    "LayoutUnit",
    "LayoutUnitType",
    "ParserEscalationConfig",
    "ParserEscalationDecision",
]
