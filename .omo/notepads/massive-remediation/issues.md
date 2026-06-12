# Issues — Massive Remediation

## Known Gotchas
- GRAPH_LAYERS: Oracle confirmed does NOT exist anywhere, must create from scratch
- Test collection vs execution: Governance tests pass collection but CLI rejects 'doctor' 
- rag_image_ingestion_mode: Read 0 times by core pipeline; rag_ocr_mode: 40+ refs
- FEATURE_LEDGER: 44 features have complete code but marked ABSENT
- .doc/.xls: Mapped to DOCX/XLSX loaders that can't read legacy formats
- query_history: Module-scope list — lost on every server restart
