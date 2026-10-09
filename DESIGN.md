# Design

## Source of truth

- Status: Active for conservative extensions of the existing candidate UI;
  not an approved redesign or production accessibility certification.
- Last refreshed: 2026-09-07.
- Primary product surfaces: authenticated tenant control plane in
  `frontend/frontend-mookup/`; the backup sibling is not an implementation target.
- Evidence reviewed: `src/styles.css`, `src/App.tsx`, `src/components/Layout.tsx`,
  local `ui/{button,input,label,textarea}` components, `AgentCreate.tsx`,
  `AgentConfig.tsx`, `AuthContext.tsx`, `api/hooks/useAgents.ts`, the selected
  P0/P1/P2 plan and readiness matrix. No separate design brief or approved
  screenshot reference was found. Existing source is the visual baseline.

## Brand

- Observed personality: dark, restrained operational dashboard, indigo accents.
- Trust signals: real API-backed state, explicit tenant/version identity,
  errors and capability gates. Do not call fake/local checks live certification.
- Avoid: new branding, decorative graphics, unsupported availability claims.

## Product goals

- Complete supported administrator workflows without leaving inert controls.
- Reporting: display persisted totals and real time-window aggregates. Missing
  required API data is an error, not a zero; valid numeric zero remains visible.
- Agent flow: create shell, author a draft, review it, publish, inspect active
  routing and roll back to a previous published version.
- Non-goals: provider/media deployment controls, credential entry, RAG or
  additional integration surfaces, a new design system.
- Success: browser actions persist correct tenant-scoped API state and explain
  failures without losing user input or silently changing active routing.

## Personas and jobs

- Tenant admins configure and publish agents; operators/viewers inspect them.
- Superusers retain the existing backend exception.
- Inference: operational users need the active version and consequence of
  publication made visible before editing. UI gating is not authorization;
  the API always checks the agent's stored owning tenant.

## Information architecture

- Preserve sidebar navigation and `/agents/new`, `/agents/:id/config`,
  `/agents/:id/tools`, `/agents/:id/test`.
- On configuration pages show current state first, then draft authoring and
  version history. Draft creation never implicitly publishes.
- Establishment directory/overview are account-wide discovery surfaces, including
  the overview reached after creating a tenant while retaining the current workspace.
  State this scope on the overview; it must not silently switch the workspace.
  Operational resource details (calls, agents, campaigns) remain workspace-bound.
- Establishment details link to `/establishments/:id/members`. Normal-user membership
  management requires that route ID to match the selected workspace. Global superusers
  may administer an explicit route tenant without joining it; fetch its actual name
  and prominently label Global administration, stating the workspace was not switched.

## Design principles

- Reuse existing components/tokens and API hooks.
- Distinguish draft, published/active and archived states in text, not color alone.
- Prefer explicit separate Save draft, Publish and Roll back actions.
- Tradeoff: a bounded advanced JSON configuration field may expose the actual
  tool contract until a validated tool catalog/editor is available; never imply
  that saving tool configuration enables global CRM/provider capabilities.

## Visual language

- Observed colors: slate background/surfaces, foreground `#f8fafc`, muted
  `#94a3b8`, indigo primary `#6366f1`; use existing CSS variables.
- Typography: Inter/system sans, existing heading and label hierarchy.
- Layout: existing `.section`, `.card`, `.grid-2` and 8/16/24px spacing rhythm.
- Shape: existing rounded cards and 12px controls; no new elevation system.
- Motion/icons: existing button states and lucide icons only; no new animation.

## Components

- Reuse Button, Input, Label, Textarea, existing card/grid classes.
- Tenant selection extends the existing header with a labeled native select
  only when multiple authenticated memberships exist; retain the static name
  for a single membership. Keep the selected role visible and names shrinkable.
  A small Refresh access action reloads authoritative memberships and reports
  failure without inventing access. No new component library or modal system.
- Dashboard activity keeps its existing chart/range layout. Range buttons fetch
  tenant-scoped zero-filled UTC buckets (current hour/day plus the preceding
  23 hours or 6/29 days); explain the UTC/current-bucket convention. Expose the
  returned count and bucket count to assistive technology. Loading and errors
  must not show old-range values as the selected range.
- Changed component: AgentConfig adds an admin-only draft form and version
  action list. Do not add libraries or global component abstractions.
- Preserve read-only content for non-admins and show loading/error/empty states.

## Accessibility

- Target for new controls: semantic native forms, associated labels, visible
  focus, keyboard-operable buttons and readable inline validation.
- Use alert/status semantics for errors/success. Do not communicate state using
  color alone. Long prompts/configuration must wrap or scroll within their card.
- Whole-product WCAG conformance, contrast audit and reduced-motion coverage
  remain unverified, not silently claimed.

## Responsive behavior

- Preserve the desktop sidebar and existing visual tokens. Below 900px, use a
  normal-flow navigation disclosure rather than a new modal/drawer system.
  Its native button exposes expanded state and controls the labeled primary nav;
  collapsed links must not remain keyboard-focusable. Escape closes the nav and
  returns focus to its trigger; choosing a route closes it and moves focus to
  the main region. Desktop navigation stays available without a toggle.
- Verify 390px phone, 768px tablet and 1440px desktop viewports. Page content,
  tenant identity, breadcrumbs and actions wrap; grids can shrink to available
  width. Dense tables/code may scroll inside their own region, never widen the
  document. Do not conceal overflow by clipping the root or main region.
- New forms/actions must wrap on narrow viewports and avoid horizontal overflow.
- Do not make essential actions hover-only.

## Interaction states

- Tenant switching: assumed conservative workflow is a native confirmation
  explaining that switching opens the dashboard, discards unsaved page changes
  and closes local browser audio. Cancel leaves selection and page intact.
  Accept validates the ID against current authenticated memberships, replaces
  the route with `/dashboard`, clears old reads and remounts tenant-owned content.
  This closes local media only; it never issues a provider hangup command.
- Pending writes: disable switch/refresh controls and reject switching again at
  execution time while any mutation is pending. Already-submitted writes cannot
  be undone by clearing a client cache. Late direct downloads must not fire
  after their page/tenant has been left.
- Access refresh: reconcile the selected name/role from `/auth/me`; revoked
  access selects an authorized fallback, and zero memberships clears storage
  and selection. A role/tenant change resets tenant-owned content. Old auth
  responses cannot restore a logged-out session.
- Establishment creation: refresh authoritative memberships after the successful
  create response, retaining an existing selected tenant. If access refresh
  fails, explain that the establishment was created and offer a GET-only
  Refresh access retry; never repeat the create request. Keep creation fields
  visible but disabled after success, and prevent late navigation after leaving
  the page. A first membership may reset the workspace to the dashboard.
- Tenant-owned detail URLs: reject a resource whose owning establishment differs
  from the selected workspace, including pasted URLs and browser history. The
  API's account-wide membership authorization remains the security boundary.
- After a confirmed switch, focus the main region; cancellation keeps the
  native selector usable. Verify keyboard selection and narrow layouts.
- Loading: existing indicators, no misleading empty-version claim while loading.
- Empty: explain that a new agent needs a published draft.
- Error: display API/validation failure, retain draft fields, catch rejected
  mutation promises. Do not navigate or claim success after failure.
- Success: show persisted draft/version identity and refreshed active state.
- Disabled: pending mutations prevent duplicate submissions; non-admins get
  read-only explanations instead of mutation controls.
- Members: show real account names/emails and tenant roles (`admin`, `operator`,
  `viewer`) in wrapping cards. Reuse native labeled selects and explicit Save role
  buttons. Admins can add an account by email; existing accounts join immediately.
  Unknown emails create pending records only: state plainly that no email is sent
  and acceptance is unavailable. Do not show a fabricated invitation lifecycle.
- Removal: confirm that only this tenant membership is removed, not the account.
  Confirm self-demotion as loss of tenant administration; for global superusers,
  explicitly state that global administration remains available. After either changes
  one's own access, refresh `/auth/me`; freeze writes on refresh failure and offer
  GET-only retry. Server-side last-admin conflicts remain visible and preserve input.
- Slow/offline: preserve input; do not automatically retry publication.

## Content voice

- Match existing concise English operational labels. Preserve user-provided
  names/prompts unchanged; never invent a live availability guarantee.
- Explain publication affects new calls/simulations, not that it deploys media.

## Implementation constraints

- React/TypeScript/Vite and handcrafted CSS; no new dependencies.
- Only control-plane API access, never direct runtime/provider requests.
- Avoid additional route-wide dependencies. Load operational page modules on
  navigation, retaining eager authentication and the shared shell. Keep a visible
  accessible loading state inside main content so navigation stays usable.
  Chunk-load failures need a recoverable message rather than a blank app.
- Measure the production entry/static-import closure and actual requested JS,
  not only the largest chunk. Initial unauthenticated navigation must not fetch
  reporting/chart pages. Preserve route paths, tenant/auth gates and existing
  behavior; do not suppress size warnings to claim an optimization.
- Verify real local API/browser create/draft/publish/rollback and read-only role
  behavior, plus typecheck/build. Capture desktop/narrow screenshots and inspect
  against the existing style; visual checks do not certify media or live calls.

## Open questions

- [ ] Owner: user — final brand/accessibility/browser support targets remain
  unspecified; conservative existing-style implementation is assumed.
- [ ] Owner: release — launch scope/repository and authorized isolated staging
  still require confirmation. No new external authority is inferred here.
