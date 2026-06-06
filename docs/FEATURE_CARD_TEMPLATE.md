# Feature Card Template

Use this template for every Wave 1-14 feature card. Fill every section before implementation starts.

## Feature ID
- Example: `wave-1.3-feature-flag-policy`

## Category
- Example: `foundation`, `provider`, `retrieval`, `graph`, `agent`, `analytics`, `web`, `vault`, `dashboard`, `cross-cutting`

## Current Status
- Example: `absent`, `scaffold_only`, `implemented_disabled`, `implemented_gated`, `production_ready`

## Target Status
- Example: `implemented_gated`

## Must Have
- List the required behavior, safety gates, and evidence that must exist before the feature can ship.

## Must NOT Have
- List explicit scope prohibitions, unsafe defaults, and rejected shortcuts.

## Dependencies
- List prerequisite feature cards, schema changes, provider contracts, capability gates, and docs.

## Config Flags
- List every feature flag, its default posture, and any rollback toggle.

## Capability Registry Behavior
- Describe the registry entry, lifecycle state, fallback reason, and eval-gate linkage.

## Provider Requirements
- Describe required or optional providers, missing-dependency fallback, and no-network defaults.

## Storage Impact
- Describe tables, indexes, migrations, persisted artifacts, or note `none`.

## Public Surfaces
- Describe the public API, CLI, dashboard, or library surfaces that expose the feature.

## Test Evidence Requirements
- Describe the deterministic tests, failure-path tests, missing-dependency tests, and evidence paths required.

## Docs Required
- List the docs files or runbooks that must be updated.

## Observability requirements
- Describe required logs, metrics, traces, request IDs, or redaction checks.

## Rollback/Fallback behavior
- Describe the safe-disable path, fallback behavior, and rollback controls.

## Acceptance Commands
- List the exact commands that must pass before the feature card is accepted.

## Lifecycle Proof
- Describe the concrete proof that the target lifecycle state was reached, such as a passing eval gate, test output, or QA artifact.
