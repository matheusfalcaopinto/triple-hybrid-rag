# Decisions — Massive Remediation

## 2026-06-07T05:36:00Z Safety Policy
- 3-Tier safety policy agreed by all hyperplan members
- All Wave 0-3 work must preserve existing functionality
- No regressions allowed

## Key Architectural Decisions
- Task 1: Add thr-dashboard entry point (1 line in pyproject.toml)
- Task 2: GRAPH_LAYERS created from scratch (doesn't exist anywhere)
- Task 5: Swap _load_text_file → DocumentLoader in rag.py:103
- Task 6: Merge rag_image_ingestion_mode → rag_ocr_mode with deprecation
