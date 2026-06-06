"""Contract definitions for optional code-aware ingestion.

This module intentionally contains constants only. Code parsing, repository
traversal, archive expansion, and AST extraction are deferred to later tasks.
"""

from __future__ import annotations

CODE_INGESTION_FEATURE_FLAG = "rag_code_ingestion_enabled"
CODE_INGESTION_EXPLICIT_MODE = "code"
CODE_INGESTION_DISABLED_MODE = "disabled"

CODE_INGESTION_SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "python",
    "typescript",
    "javascript",
)
CODE_INGESTION_SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
)

CODE_INGESTION_PARSE_STATUSES: tuple[str, ...] = (
    "parsed",
    "degraded",
    "unsupported",
    "parse_error",
    "skipped_ignored",
    "skipped_binary",
    "skipped_oversize",
    "skipped_secret",
)

CODE_GRAPH_NODE_TYPES: tuple[str, ...] = (
    "code_file",
    "code_module",
    "code_symbol",
)
CODE_GRAPH_RELATION_TYPES: tuple[str, ...] = (
    "defines",
    "imports",
    "depends_on",
)
CODE_GRAPH_TABLES: tuple[str, ...] = (
    "rag_code_files",
    "rag_code_modules",
    "rag_code_symbols",
    "rag_code_edges",
)

CODE_INGESTION_DEPENDENCY_REVIEW_REQUIREMENT = (
    "Parser dependencies for code-aware ingestion require explicit dependency and license "
    "review before enablement; runtime must stay dependency-free until that review is recorded."
)
CODE_INGESTION_LICENSE_REVIEW_REQUIREMENT = (
    "Repository content and parser outputs must preserve tenant isolation and source license "
    "metadata; unsupported or unreviewed license conditions must fail closed before graph writes."
)
