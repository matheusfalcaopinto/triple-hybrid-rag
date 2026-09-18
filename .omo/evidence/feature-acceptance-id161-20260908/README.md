# ID161 pluggable_strategy_pattern acceptance proof

Prepared runner for a bounded local library-only proof of feature 161.

Scope:
- Capability: `pluggable_strategy_pattern`
- Interface: `library`
- No flags/runtime flags, no dependencies, no storage impact, and no evaluation gate in the current effective feature record.
- Uses deterministic custom implementations of the `RAGStrategy` protocol.
- Does not use model inference, external providers, network, browser, Docker, or runtime database.

Runner command, intentionally not executed before final freeze:

```bash
uv run --no-sync python .sisyphus/evidence/feature-acceptance-id161-20260908/run_id161_strategy_acceptance.py --artifact-root .sisyphus/evidence/feature-acceptance-id161-20260908 --tenant-id e2e-a-0a554030f9
```

The runner will create:
- `corpus/strategy-contract.txt`
- `artifacts/valid_input.json`
- `artifacts/invalid_input.json`
- `artifacts/tenant_a_b.json`
- `manifest.json`
- `summary.json`

Coverage cases:
- `valid_input`: register/select/swap strategies, preserve `SearchResult` fields, forward kwargs.
- `invalid_input`: duplicate strategy `ValueError`, unknown strategy `KeyError`.
- `tenant_a_b`: separate strategy/router/registry/config contexts, tenant kwargs forwarding, and propagation of a custom tenant guard. This is not a production auth/RLS proof.

The runner also calls `import_acceptance_manifest` as a local preview only. Final DB publish/readback/wrong-tenant rejection is intentionally deferred until root signals final Python freeze and importer/matrix context is regenerated. The publish tenant is the existing synthetic tenant `e2e-a-0a554030f9`; the strategy-context B label is not a DB tenant and must not be inserted silently.

Binding/import policy:
- The runner recomputes eval binding with `RAGConfig()` in the same cwd/env expected by the importer CLI.
- Router selection uses actual `RAGConfig(rag_strategy=...)` objects and mutates the public `rag_strategy` field when proving runtime swap.
