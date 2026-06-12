# Task 8 Mocked Dashboard Happy Path

- Uploaded a fixture document through the browser and asserted completed ingestion plus `Entities: 3` from explicit extraction fields.
- Ran Query Explorer with deterministic `/v1/query`, asserted generated answer text, `[c1]`, nonzero `rerank 0.910`, `final 0.940`, evidence text, graph relation `VERIFIES`, and trace badge.
- Loaded Review Queue from mocked `/v1/ingestion/review/candidate-facts` and asserted the object-side fact `Rare Earth Magnet -> Electric Vehicle Motor` plus evidence/citation content.
- Loaded Claims/Evidence from mocked `/v1/provenance/claims` and asserted claim, persisted evidence span, citation, and missing-evidence state rendering.
- Screenshot: `.sisyphus/evidence/task-8-e2e-happy.png`.
