# Feature acceptance evidence

`thr eval --acceptance-manifest` validates evidence for a single non-excluded
feature against its current effective registry requirements. Validation does not
change feature flags, lifecycle labels, runtime promotion gates, or the packaged
implementation matrix. Acceptance is specific to a tenant and runtime context.

## Run and preserve evidence

Use a reviewed local runner that exercises every declared interface and required
case. Each evidence artifact must contain actual observations from execution,
the verification command, testcase, capability, tenant, and `EvalGateBinding`.
The supported formats are context-bearing JUnit XML and
`feature-acceptance/v1` runner JSON. The validator checks artifact hashes and
metadata consistency; it does not establish the identity or trustworthiness of
the runner. Only import evidence produced by trusted local validation runs.

`thr operations e2e-status` reports runner readiness with `status: pending` and
`execution_state: not_run`; it does not execute or certify tests. Runner JSON
artifacts that explicitly declare `executes_tests` must set it to `true`, and
an explicit `execution_state` must be `completed`. Skipped JUnit cases and
contradictory non-execution metadata cannot provide passing acceptance evidence.
JSON artifacts with `skipped: true` or a nonempty `skip_reason` are also rejected.
When supplied, a `check_details` object must contain named checks whose values
are all literal `true`; an empty object or a failed check cannot pass. Sequence
`checks` must include an actual assertion name. Record the command that executed
the reviewed test script, not a placeholder, no-op or inline shell/Python snippet.

Compute the binding with `build_eval_gate_binding` and the same `RAGConfig()`
environment, TOML settings, working directory, corpus, and runtime resources that
will be used by the import command. A change in configuration, model, corpus,
schema, or packaged code invalidates incompatible evidence. Do not replace an
old artifact's binding with a new one without executing its checks again.

Store manifests, corpus fixtures, evidence, and command output outside packaged
runtime resources. An evidence directory such as `.sisyphus/evidence/<run>/` is
suitable inside a checkout. Package source, database resources, dashboard
resources, and the bundled agent skill are rejected as input/output locations.

## Runtime measurements

A `RuntimeFeatureEvalContext` factory must count actual provider invocations for
each evaluated request. Supply `provider_call_counter(context, request, response)`
returning that request's count, measured at the provider invocation boundary.
When using cumulative counters, return the difference since the preceding
request. A cache hit contributes zero new calls. The evaluator reports the
maximum count across requests, not the total for the dataset.

A ledger placeholder budget is exposed as `configured: false`. Passing or
promotable runtime gate publication is blocked with `runtime_budget_unconfigured`
until the capability has a reviewed runtime budget. Placeholder latency/call
values are not measured provider limits. Contract acceptance for features without
a declared evaluation gate retains its separate requirements below.

Fresh responses may instead carry `metadata.runtime_metrics.provider_calls`.
Cached response metadata is not accepted as fresh measurement. Estimated
`budget.usage` values are not provider-call evidence. Real-provider or promotable
runs fail when any request lacks a valid nonnegative integer measurement.
Requesting `promotion_eligible=true` while `real_provider_validation=false`
raises before either runtime branch executes or a gate is published.

Named corpora need a concrete revision or a directory whose contents can be
fingerprinted. Inline cases retain their deterministic content revision. A
binding must match the context actually executed, including tenant, effective
configuration, model, corpus, schema and runtime code.

## Manifest contract

A manifest uses version `feature-acceptance-manifest/v1` and identifies:

- `feature_id` and/or `capability_id`, resolving to the same included record;
- `tenant_id`, matching the explicit CLI tenant;
- `corpus.id`, with revision and/or an existing corpus directory when used by
  the runner's binding;
- `metrics`, including literal `"pass": true` and all metrics required by the
  feature's registered evaluation contract;
- `coverage`, keyed by declared interface, containing the required case entries
  with command, testcase, relative artifact path, SHA-256, capability and binding;
- optional `suite`, `completed_at`, and `evidence_path` for the persisted record.

The base cases are valid input, invalid input, and tenant A/B behavior appropriate
to the interface. Flags and durable storage add disabled and restart cases.
`requires_dependency_unavailable_case` identifies the additional unavailable case.
Dependencies remain conservative unless explicitly reviewed as catalogue-only:
Features157 and160 exclude only their exact `ledger.feature.154` prerequisite.
Any additional dependency restores that requirement. Named/runtime dependencies
always require the case, even if an explicit false value is supplied. Older
feature dictionaries without the field retain the dependency-based requirement.
A custom strategy's isolated contexts are not evidence of database RLS or HTTP
authorization.

Features without a declared evaluation gate or metric contract may use contract
acceptance. A declared gate with missing metrics or thresholds remains blocked;
do not substitute generic retrieval thresholds. Any metric contract declared in
the manifest must match the registry.

## Validate, then publish

Validation is local and does not open the configured database:

```bash
uv run --no-sync thr eval \
  --acceptance-manifest .sisyphus/evidence/<run>/manifest.json \
  --artifact-root .sisyphus/evidence/<run> \
  --tenant <tenant-id> \
  --output .sisyphus/evidence/<run>/validation.json
```

After validation, publish to the explicitly configured validation database by
adding `--persist-acceptance`. This is a database write: configure the intended
database before executing it. Do not point a synthetic acceptance run at an
existing production database. Credentials belong in the process environment,
not in manifests or evidence files.

Publication uses the existing tenant-scoped evaluation repository and a separate
`feature-acceptance.<capability-id>` gate. The command reads back the exact gate
and latest run it published, validates the stored evidence again, and reports
the run ID. A readback failure is an error; publication may already have committed,
so inspect the recorded state before retrying.

`--artifact-root` and `--persist-acceptance` require `--acceptance-manifest`.
Acceptance import cannot be combined with candidate configuration overrides or
`--feature`; those belong to runtime evaluation. A passing fixture smoke run,
source reference, broad test log, or legacy catalog status is not a substitute
for this feature-specific evidence.
