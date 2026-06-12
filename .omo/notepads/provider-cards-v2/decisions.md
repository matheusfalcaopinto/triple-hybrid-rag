# provider-cards-v2 — Decisions

## Architecture
- One-page UX: everything on Providers page, no cross-page workflow
- Click-to-select: one click activates ready profile, non-ready cards disabled
- UUIDs: hidden from user, used internally for API calls only
- ConfigPanel: 8 fields removed permanently, 2 kept as system-level knobs
- AdminModelSetup: embedding/reranker groups deleted entirely (escalation from banner-only)

## Deferred
- User mentioned "other objection for later" — may result in follow-up work
