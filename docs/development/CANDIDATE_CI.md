# Manual candidate verification (no publication)

`.github/workflows/verify-candidate.yml` is a manual GitHub-hosted scaffold for
the existing `scripts/verify_p0_p1.sh all` gate. It does not publish packages,
images, artifacts or releases, deploy services, place calls, or certify production.
No hosted execution is implied by local wrapper/contract tests.

## Required reviewed inputs

The workflow must be committed on the confirmed destination's default branch
before GitHub exposes manual dispatch. Select the intended product branch/ref;
the workflow checks out its exact `github.sha`, not a moving branch during tests.
Supply a reviewed public OpenCall `owner/repo`, its full lowercase 40-character
commit SHA and an exact Playwright `N.N.N` version. There are no fabricated
engine defaults. The selected engine commit must include its `uv.lock` and
`pyproject.toml`, with the supported `dev` extra. Product Python/npm locks and
manifests must likewise be tracked and present. Current untracked working-tree
inputs are not automatically part of any immutable release.

A SHA is identity, not trust: installation and tests execute both repositories'
code. Dispatch only reviewed product/engine code. Use the declared disposable
GitHub-hosted runner, not a persistent machine holding secrets or existing DBs.
The workflow has `contents: read`, no secrets bindings, no persisted checkout
credentials and no reusable caches. It is not tokenless: GitHub actions still
have access to the job token. A separate private/internal engine requires an
explicitly designed and authorized authentication path; this scaffold does not
invent or request a broad token.

## What runs

1. Validate repository/SHA/browser input grammar before engine checkout.
2. Verify exact product/engine HEAD, independent Git roots, clean tracked and
   untracked state, required tracked files, and no actual `.env*` inputs in the
   root/backend/frontend/engine run locations. Example/sample/template files are allowed;
   the checker never reads dotenv contents.
3. Provision Python3.13 root and Python3.12 backend/engine with existing locks;
   root uses its dev group, backend/engine their dev extra. Run frontend `npm ci`.
4. Install the explicitly selected Playwright into runner scratch, provision
   Chromium/system libraries and provide absolute module/browser paths. Product
   dependency manifests are not rewritten to add this external browser runtime.
5. Provision the six existing test images plus external bases extracted from
   the shipped Dockerfiles. Print resolved image digests. Existing product tests
   retain `--pull never`; Testcontainers has a separate implicit-pull behavior,
   and release Docker builds install locked packages. The whole gate is not
   described as offline or byte-reproducible.
6. Revalidate source snapshots and required executable/browser paths. Invoke
   the unchanged `all` gate once with a small environment allowlist, explicit
   local/fake engine settings, and no inherited provider credentials, DB URLs,
   PYTHONPATH or pytest bypass/opt-in flags. The canonical gate owns its opt-ins.
   Any missing prerequisite or failing stage fails the workflow; no skip fallback.
   Python executable symlinks retain their virtual-environment identity. Git
   inspection discards inherited Git context variables and global/system config.

The all sequence remains release-inputs, root, backend, frontend, OpenCall,
static, integration, release-images. It includes browser tests, real disposable
PostgreSQL/PostgREST/Redis/nginx, product-engine fake-provider integration and
release image checks. The image gate builds only temporary test images and
uses fixture-owned cleanup; it does not push to a registry. Root `tool_validator`
CLI performs its local schema mode, not a paid remote validation.

## Local inspection and execution boundary

`python scripts/ci_candidate.py inputs` validates `CI_ENGINE_REPOSITORY`,
`CI_ENGINE_SHA`, and `CI_PLAYWRIGHT_VERSION`. `snapshot` additionally needs
`CI_PRODUCT_SHA` and `OPENCALL_ROOT` (or `--engine-root`). These modes are
preflight-only and do not install packages or run application code. `--root`
defaults to this repository. A dirty development checkout should fail snapshot.

`run` adds required absolute `VOICE_AGENT_PYTHON`, `BACKEND_PYTHON`,
`OPENCALL_PYTHON`, `PLAYWRIGHT_MODULE_PATH`, and `CHROME_EXECUTABLE_PATH`, then
executes all gates. It is not a safe read-only probe: use it only on deliberately
prepared disposable, reviewed checkouts with Docker/build/test capacity. It
neither installs prerequisites nor pulls images for the operator. Do not run it
against a credentialed working tree or existing application databases.

## Remaining qualification work

Commit/review the release inputs and workflow in the confirmed repository, select
the real reviewed engine/browser inputs, and observe a complete hosted run.
Python patch versions, the hosted runner and test-image tags may move; resolved
image digests are logged, not converted into immutable fixture declarations.
Production base image digests are already pinned in the Dockerfiles. Browser
package version pinning alone is not a complete independent browser lock/archive.
These limits remain distinct from the immutable product/engine/action commits.

No local mock-command test proves remote provisioning, full engine compatibility,
all-gate success or production readiness. Managed CRM, producer handoff continuity,
provider media/Coturn, deployment/rollback and operational certification still
need their own scoped evidence and authority.

## Upstream references and action pins

The workflow pins checkout v7.0.1, setup-python v7.0.0, setup-node v7.0.0 and
setup-uv v10.1.0 to their verified full upstream commits; uv itself stays0.8.3.
The action runtimes use Node24 independently of the project's Node22 runtime.

- [GitHub manual workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onworkflow_dispatch)
- [GitHub secure input handling and immutable action pins](https://docs.github.com/en/actions/reference/security/secure-use#good-practices-for-mitigating-script-injection-attacks)
- [Checkout v7.0.1](https://github.com/actions/checkout/releases/tag/v7.0.1)
- [Setup Python v7.0.0](https://github.com/actions/setup-python/releases/tag/v7.0.0)
- [Setup Node v7.0.0](https://github.com/actions/setup-node/releases/tag/v7.0.0)
- [Setup uv v10.1.0](https://github.com/astral-sh/setup-uv/releases/tag/v10.1.0)
- [GitHub token scope](https://docs.github.com/en/actions/tutorials/authenticate-with-github_token#using-the-github_token-in-a-workflow)
