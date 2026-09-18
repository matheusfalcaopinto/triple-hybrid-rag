from __future__ import annotations

import argparse

from triple_hybrid_rag.cli_ingestion import (
    add_table_aware_ingest_arguments,
    table_aware_options_from_args,
)


def test_table_aware_ingest_arguments_map_to_canonical_config_key() -> None:
    parser = argparse.ArgumentParser()
    add_table_aware_ingest_arguments(parser)

    enabled = table_aware_options_from_args(parser.parse_args(["--table-aware"]))
    disabled = table_aware_options_from_args(parser.parse_args(["--no-table-aware"]))
    default = table_aware_options_from_args(parser.parse_args([]))

    assert enabled.config_overrides() == {"rag_semantic_chunking_preserve_tables": True}
    assert enabled.source_metadata() == {
        "table_aware_ingestion": {
            "requested": True,
            "config_key": "rag_semantic_chunking_preserve_tables",
        }
    }
    assert disabled.config_overrides() == {"rag_semantic_chunking_preserve_tables": False}
    assert default.config_overrides() == {}
    assert default.source_metadata() == {}
