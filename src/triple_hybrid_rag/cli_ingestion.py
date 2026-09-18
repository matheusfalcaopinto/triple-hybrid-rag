"""Ingestion CLI seams owned outside the top-level parser.

The top-level ``thr ingest`` parser is assembled in ``cli.py``.  This module
keeps capability-specific ingestion flags testable and packageable without
requiring the graph/governance workers to edit the shared dispatcher directly.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TableAwareIngestCliOptions:
    """CLI overrides for the canonical table-aware ingestion stage."""

    preserve_tables: bool | None = None

    def config_overrides(self) -> dict[str, bool]:
        """Return RAGConfig keyword overrides represented by this CLI option set."""

        if self.preserve_tables is None:
            return {}
        return {"rag_semantic_chunking_preserve_tables": self.preserve_tables}

    def source_metadata(self) -> dict[str, Any]:
        """Return audit metadata that explains operator table-aware intent."""

        if self.preserve_tables is None:
            return {}
        return {
            "table_aware_ingestion": {
                "requested": self.preserve_tables,
                "config_key": "rag_semantic_chunking_preserve_tables",
            }
        }


def add_table_aware_ingest_arguments(parser: argparse.ArgumentParser) -> None:
    """Add table-aware ingestion controls to an existing ``thr ingest`` parser."""

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--table-aware",
        dest="table_aware",
        action="store_true",
        default=None,
        help="Enable canonical table-aware extraction for this ingest run.",
    )
    group.add_argument(
        "--no-table-aware",
        dest="table_aware",
        action="store_false",
        help="Disable canonical table-aware extraction for this ingest run.",
    )


def table_aware_options_from_args(args: argparse.Namespace) -> TableAwareIngestCliOptions:
    """Resolve table-aware CLI arguments into canonical config/source metadata."""

    value = getattr(args, "table_aware", None)
    if value is None:
        return TableAwareIngestCliOptions()
    return TableAwareIngestCliOptions(preserve_tables=bool(value))
