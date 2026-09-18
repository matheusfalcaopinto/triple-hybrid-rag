# Draft: Feature Prioritization + Android Web-App UI Redesign

## Requirements (confirmed)
- User wants to "review all features and implementations that are missing completly or patially and still are great features to implemented now."
- User wants to "filter out the still good ones to be implemented later on."
- User wants many questions about the candidate features before planning.
- User wants to "Use open design to generate an alternative options for ui/ux based on our current one."
- User wants the UI direction to be "something different" and responsive on Android, turning into a web app.

## Technical Decisions
- Combine the feature prioritization and UI/UX redesign into one planning interview unless the user chooses to split them.
- Treat the likely gap source hierarchy as: `gap-analysis-report.md` for research-vs-code gaps, `docs/RESEARCH_ADOPTION_MATRIX.md` for broad adoption status, and `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` for dashboard/web implementation drift and resolved work.
- Use a bold UI direction rather than a conservative refresh; final direction still requires user choice.

## Research Findings
- `gap-analysis-report.md:956-1026`: critical/high ROI research gaps include Contextual Retrieval, BGE-M3, Utility LLM, Answerability Detection, PII Masking, ColPali, language detection, audio/video ingestion, negative rejection metrics, and enriched `embedding_text`.
- `docs/RESEARCH_ADOPTION_MATRIX.md:321-332`: 168 cataloged features; 46 DONE, 17 PARTIAL, 14 SCAFFOLD, 14 GATED, 77 ABSENT.
- `docs/RESEARCH_ADOPTION_MATRIX.md:336-379`: immediate roadmap favors completing scaffolds/ungating existing work before large new builds.
- `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:193-218`: several dashboard/API surfaces were previously absent/scaffold and later implemented in Tasks 3, 5, 7, 8, 10, 11, 12, 13.
- `src/triple_hybrid_rag/cli.py:13-93`: current CLI source only registers `ingest` and `retrieve`, conflicting with older governance CLI claims.

## Open Questions
- Which feature value lens should dominate: retrieval quality, production safety, cost/local-first, multimodal ingestion, dashboard/web-app UX, or research breadth?
- Should this produce one combined plan or separate plans for backend feature work and UI/UX redesign?
- Which Android web-app target is desired: responsive web only, installable PWA, offline-capable PWA, or app-shell-first mobile dashboard?
- Which bold UI direction should anchor the redesign?

## Scope Boundaries
- INCLUDE: prioritization of missing/partial/scaffold/gated features; Android-responsive dashboard/web-app UX direction; plan-ready implementation sequencing.
- EXCLUDE: code implementation during planning; editing dashboard/source files; provider/live API checks; Docker/npm installs unless later explicitly planned.
