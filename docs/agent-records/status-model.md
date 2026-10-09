# Status and time model

This document defines how the companion `status.tsv` records dates, provenance,
scope, results, and supersession. It does not change the frozen ten-column
acceptance header in `inventory.tsv`. Status rows join to that inventory by
`path_or_opaque_id` and may repeat a source for distinct runs or bounded claims.

## Fields and schema

`status.tsv` is UTF-8 TSV with one header and exactly these 12 columns, in this
order. Every cell is required. Use `none` when no supersession applies, `UNKNOWN`
when a value cannot be substantiated, and `PRIVATE_LOCAL` instead of disclosing a
private path or hash.

| Column | Meaning |
| --- | --- |
| `path_or_opaque_id` | Exact public inventory key for the source record. |
| `recorded_at` | Date the source record states it was created or the run was recorded. Use ISO `YYYY-MM-DD`, or `UNKNOWN`; this is not inferred from a file timestamp. |
| `valid_for` | Exact run, scope, and temporal limit to which the row applies. Never imply validity for later runs or overall readiness. |
| `source_sha256` | SHA-256 of the cited source bytes at this check, or `PRIVATE_LOCAL`/`UNKNOWN`. |
| `source_git_state` | Git state observed for that source at `last_checked_at`, such as `untracked; status ??; not ignored`; use `UNKNOWN` if not checked. Not a historical state. |
| `target_repo` | Repository the source explicitly concerns. Do not confuse its storage location with its target. |
| `evidence_level` | Evidence kind and boundary, such as dated narrative, frozen local verification, independent bounded review, or offline test run. |
| `verdict` | One of `CURRENT`, `HISTORICAL`, `SUPERSEDED`, `PROPOSAL`, `PASS`, `FAIL`, `INCONCLUSIVE`, `NOT_RUN`, `BLOCKED`. Run verdicts are attached to one run and scope. |
| `supersedes` | Earlier status row identifier superseded by this row, or `none`. Supersession is not deletion of an earlier outcome. |
| `superseded_by` | Later status row identifier that explicitly supersedes this row, or `none`. |
| `last_checked_at` | Date this curator checked the source bytes and Git state, in ISO `YYYY-MM-DD`; it is not the source's report date. |
| `source_reference` | Existing source path plus section, table, or lines that support the row. |

Rows use stable IDs in `supersedes` and `superseded_by`, written in
`valid_for` as the prefix before the scope description. Each ID is unique.
This schema is strict: no extra columns, missing cells, duplicate IDs, or
unresolvable source references.

## Time, identity, and current orientation

`recorded_at` is a source's declared report/run date. It is not a Git commit date.
Report dates come from the dated source itself. A commit date may be stated only
when independently obtained from Git history for that exact content; no commit
date is asserted in the example rows below. `last_checked_at` records this
curation's observed local checkpoint. File modification times do not establish
authorship, run time, or a commit.

`source_sha256` identifies the bytes checked, not the truth or quality of the
claim. `source_git_state` describes Git state when checked, not when the report
was written. `target_repo` disambiguates a document stored here from work that
targets another repository. `evidence_level` describes what the source actually
proves, not what its verdict sounds like.

`CURRENT` means present-tense orientation only. It never means "latest test
passed" and is not a certification verdict. A run result belongs to its dated
source, source hash, observed Git state, and `valid_for` scope. Later evidence
can close a bounded issue without erasing a historical FAIL; only explicit
`supersedes`/`superseded_by` links connect those records.

## Dated examples and limits

The September 11 RAIO-X is a morning/interim snapshot. It records the root test
suite at 948 passed, 8 skipped, 1 failed, with the sole failure in the C09B
closed-session guard. Its C09B interim FAIL remains historical. Later on
September 11, separate verification and independent review records report the
bounded C09B repair with 973 passed, 8 opt-in skips, and APPROVE/CLEAR. That
later bounded closure supersedes the interim C09B disposition only. It does not
close all of C09, the wider typing debt, or project readiness.

The September 23 call-suite report separates v4 offline execution from provider
and phone evidence. The offline run 03 result is PASS for that offline scope
only: 342 distinct tests and three composed flows passed without provider calls
or phone attempts. Provider round 02 retains its earlier FAIL. The post-fix
provider layer was NOT_RUN, so the consolidated run is INCONCLUSIVE, not a
provider PASS. The phone cases remain NOT_RUN. Do not add counts from overlapping
rounds or use the offline PASS to promote call readiness.

The sidecar's dated source references preserve report dates even when sources
are untracked. `source_git_state` and `last_checked_at` are local observations,
not proof that a run was committed or repeated.

## Tabular and claim checks

Parse the file with Python's standard-library `csv` module using `delimiter="\t"`
and `strict=True`. Assert the exact header and column count, all cells nonempty,
unique row IDs, allowed verdict values, 64-character lowercase SHA-256 values or
the documented sentinel values, source files exist, source hashes match, and
supersession references resolve. Verify each cited source's declared date and
bounded claim in its document text. Do not use a match for `CURRENT` as evidence
of a PASS. A search for `production-certified` and `READY_FOR_CALLS=true` is a
negative claim probe; qualified citations of a false value are not certification
claims.
