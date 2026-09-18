# Feature 161 pluggable strategy acceptance draft

This directory is a September 11 draft refresh of the ID161 runner. It is held
for root freeze and does not publish acceptance.

Regenerate with:

```bash
UV_CACHE_DIR=/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache uv run --no-sync python .sisyphus/evidence/feature-acceptance-id161-20260911/run_id161_strategy_acceptance.py --artifact-root .sisyphus/evidence/feature-acceptance-id161-20260911 --tenant-id resume-a-resume-51d768ac8845 --tenant-b resume-b-resume-51d768ac8845 --fixture-json /mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json
```

The evidence proves the custom `RAGStrategy` protocol path: registry, router,
runtime strategy swap, duplicate/unknown strategy errors, `SearchResult` field
preservation, and tenant kwargs propagation through isolated router contexts.

Existing named production strategy wrappers such as SelfRAG, AgenticRAG, and
CorrectiveRAG are separate feature surfaces. This draft does not claim model,
provider, quality, tenant-auth, RLS, storage, or network coverage.


Formal rerun preparation uses tenant A `resume-a-resume-51d768ac8845` and tenant B `resume-b-resume-51d768ac8845` from `/mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json`. Publication is held until root freeze and explicit authorization. The prepared commands in `reexecution-command.json` use `THR_ACCEPTANCE_DB_URL` for DB-55439 and do not embed credentials.
