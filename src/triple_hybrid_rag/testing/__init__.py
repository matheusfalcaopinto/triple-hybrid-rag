"""Packaged testing helpers for quality and compatibility workflows."""

from triple_hybrid_rag.testing.cassettes import (
    CHECK_SUCCESS_MESSAGE,
    DEFAULT_TEST_TARGETS,
    RECORD_MODES,
    CassettePolicyCheckResult,
    build_pytest_command,
    validate_cassette_policy,
)
from triple_hybrid_rag.testing.parity import (
    BehaviorParityTest,
    ParityCaseResult,
    ParityDifference,
    ParityInput,
    ParityRunResult,
    ParityTestRunner,
    SchemaMigrationResult,
    SchemaMigrationTest,
    normalize_output,
    normalize_retrieval_payload,
)

__all__ = [
    "BehaviorParityTest",
    "CHECK_SUCCESS_MESSAGE",
    "CassettePolicyCheckResult",
    "DEFAULT_TEST_TARGETS",
    "ParityCaseResult",
    "ParityDifference",
    "ParityInput",
    "ParityRunResult",
    "ParityTestRunner",
    "RECORD_MODES",
    "SchemaMigrationResult",
    "SchemaMigrationTest",
    "build_pytest_command",
    "normalize_output",
    "normalize_retrieval_payload",
    "validate_cassette_policy",
]
