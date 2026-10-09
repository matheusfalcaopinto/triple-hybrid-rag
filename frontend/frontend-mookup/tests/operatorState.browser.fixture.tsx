import React from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider, useAuth } from '../src/contexts';
import HandoffsQueue from '../src/pages/handoffs/HandoffsQueue';
import CampaignsList from '../src/pages/campaigns/CampaignsList';
import type { CampaignStatus, EstablishmentMembership } from '../src/api/types';

type HandoffMode =
  | 'remote-arrival'
  | 'claim-removal'
  | 'expiry-removal'
  | 'transient-recovery'
  | 'permanent-forbidden'
  | 'tenant-switch';

declare global {
  interface Window {
    runOperatorStateRegressionTest?: () => Promise<{
      remoteArrival: Record<string, unknown>;
      claimRemoval: Record<string, unknown>;
      expiryRemoval: Record<string, unknown>;
      transientRecovery: Record<string, unknown>;
      permanentQueueStop: Record<string, unknown>;
      tenantSwitchUnmount: Record<string, unknown>;
      campaignReadback: Record<string, unknown>;
    }>;
  }
}

const estA: EstablishmentMembership = {
  establishment_id: 'est-a',
  establishment_name: 'Tenant A',
  role: 'admin',
};

const estB: EstablishmentMembership = {
  establishment_id: 'est-b',
  establishment_name: 'Tenant B',
  role: 'admin',
};

let root: Root | null = null;
let queryClient: QueryClient | null = null;
let handoffMode: HandoffMode = 'remote-arrival';
let queueRequests: string[] = [];
let sessionPosts = 0;
let claimPosts = 0;
let claimRemovalPollsAfterClaim = 0;
let claimRemovalRemoteRemoved = false;
let campaignListRequests = 0;
let campaignStatus: CampaignStatus = 'running';
let campaignPausePosts = 0;
let campaignResumePosts = 0;

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function jsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    statusText: init.statusText ?? 'OK',
    headers: { 'Content-Type': 'application/json' },
  });
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(assertion: () => void | Promise<void>, timeoutMs = 8_000) {
  const started = Date.now();
  let lastError: unknown;
  while (Date.now() - started < timeoutMs) {
    try {
      await assertion();
      return;
    } catch (error) {
      lastError = error;
      await sleep(50);
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

function bodyText() {
  return document.body.innerText;
}

function buttonNamed(name: string): HTMLButtonElement {
  const button = Array.from(document.querySelectorAll('button')).find((candidate) =>
    candidate.textContent?.includes(name)
  );
  assert(button instanceof HTMLButtonElement, `${name} button was not rendered. Body: ${bodyText()}`);
  return button;
}

function handoffItem(id: string, establishmentId: string, status = 'queued') {
  return {
    handoff_id: id,
    call_id: `call-${id}`,
    establishment_id: establishmentId,
    status,
    mode: 'warm_browser',
    fallback_mode: 'browser',
    reason: `Reason ${id}`,
    media_session_id: `media-${id}`,
    signaling_url: `/signaling/${id}`,
    created_at: '2026-09-07T00:00:00Z',
    expires_at: '2026-09-07T00:05:00Z',
    trace_id: `trace-${id}`,
  };
}

function campaignResponse(status: CampaignStatus) {
  return {
    id: 'campaign-readback',
    establishment_id: 'est-a',
    name: 'Readback Campaign',
    agent_id: 'agent-a',
    provider: 'fake',
    channel: 'browser',
    status,
    schedule: { days: ['mon'], start: '09:00', end: '17:00', timezone: 'UTC' },
    pace_config: { max_concurrent_calls: 1, calls_per_minute: 1 },
    lead_filter: null,
    total_leads: 3,
    leads_contacted: 1,
    leads_completed: 0,
    created_at: '2026-09-07T00:00:00Z',
  };
}

function installFetchMock() {
  window.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (url.pathname.endsWith('/api/v1/auth/me')) {
      return jsonResponse({
        user: {
          id: 'operator-user',
          email: 'operator@example.test',
          display_name: 'Operator User',
          is_active: true,
          default_establishment_id: 'est-a',
          created_at: '2026-09-07T00:00:00Z',
        },
        memberships: [estA, estB],
      });
    }

    if (url.pathname.endsWith('/api/v1/calls/handoffs/queue')) {
      const establishmentId = url.searchParams.get('establishment_id') ?? 'missing';
      queueRequests.push(establishmentId);
      const requestCount = queueRequests.length;
      if (handoffMode === 'transient-recovery' && requestCount === 1) {
        return jsonResponse({ detail: 'temporary queue outage' }, { status: 503, statusText: 'Service Unavailable' });
      }
      if (handoffMode === 'permanent-forbidden') {
        return jsonResponse({ detail: 'operator cannot access handoff queue' }, { status: 403, statusText: 'Forbidden' });
      }
      if (handoffMode === 'remote-arrival') {
        return jsonResponse({ items: requestCount === 1 ? [] : [handoffItem('remote', establishmentId)] });
      }
      if (handoffMode === 'claim-removal') {
        if (claimPosts === 0) {
          return jsonResponse({ items: [handoffItem('claim', establishmentId)] });
        }
        claimRemovalPollsAfterClaim += 1;
        return jsonResponse({
          items: claimRemovalRemoteRemoved
            ? []
            : [handoffItem('claim', establishmentId, 'claimed')],
        });
      }
      if (handoffMode === 'expiry-removal') {
        return jsonResponse({ items: requestCount === 1 ? [handoffItem('expiry', establishmentId)] : [] });
      }
      if (handoffMode === 'tenant-switch') {
        return jsonResponse({ items: [handoffItem(establishmentId, establishmentId)] });
      }
      return jsonResponse({ items: [handoffItem('recovered', establishmentId)] });
    }

    if (request.method === 'POST' && url.pathname.endsWith('/api/v1/calls/handoffs/operator-session')) {
      sessionPosts += 1;
      return jsonResponse({
        operator_session_id: 'operator-session',
        establishment_id: 'est-a',
        user_id: 'operator-user',
        status: 'available',
        display_name: 'Operator User',
        last_seen_at: '2026-09-07T00:00:00Z',
      });
    }

    if (request.method === 'POST' && url.pathname.endsWith('/api/v1/calls/handoffs/claim/claim')) {
      claimPosts += 1;
      return jsonResponse({
        ...handoffItem('claim', 'est-a'),
        status: 'claimed',
        media_ticket: 'ticket-claim',
        media_ticket_expires_at: '2026-09-07T00:05:00Z',
        turn: null,
      });
    }

    if (url.pathname.endsWith('/api/v1/campaigns') && request.method === 'GET') {
      campaignListRequests += 1;
      return jsonResponse({
        items: [campaignResponse(campaignStatus)],
        total: 1,
        page: 1,
        page_size: 50,
        pages: 1,
      });
    }

    if (request.method === 'POST' && url.pathname.endsWith('/api/v1/campaigns/campaign-readback/pause')) {
      campaignPausePosts += 1;
      campaignStatus = 'paused';
      return jsonResponse(campaignResponse(campaignStatus));
    }

    if (request.method === 'POST' && url.pathname.endsWith('/api/v1/campaigns/campaign-readback/resume')) {
      campaignResumePosts += 1;
      campaignStatus = 'running';
      return jsonResponse(campaignResponse(campaignStatus));
    }

    return jsonResponse({ detail: `Unexpected ${request.method} ${url.pathname}` }, { status: 404, statusText: 'Not Found' });
  };
}

function Harness({ screen }: { screen: 'handoffs' | 'campaigns' }) {
  const auth = useAuth();
  return (
    <>
      <button type="button" onClick={() => auth.setCurrentEstablishment(estB)}>
        Switch tenant
      </button>
      {screen === 'handoffs' ? <HandoffsQueue /> : <CampaignsList />}
    </>
  );
}

async function render(screen: 'handoffs' | 'campaigns') {
  root?.unmount();
  queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  localStorage.clear();
  localStorage.setItem('access_token', 'operator-token');
  localStorage.setItem('current_establishment_id', 'est-a');
  root = createRoot(document.getElementById('root') as HTMLElement);
  root.render(
    <BrowserRouter>
      <QueryClientProvider client={queryClient}>
        <AuthProvider>
          <Harness screen={screen} />
        </AuthProvider>
      </QueryClientProvider>
    </BrowserRouter>
  );
}

function resetHandoffs(mode: HandoffMode) {
  handoffMode = mode;
  queueRequests = [];
  sessionPosts = 0;
  claimPosts = 0;
  claimRemovalPollsAfterClaim = 0;
  claimRemovalRemoteRemoved = false;
  installFetchMock();
}

async function runRemoteArrival() {
  resetHandoffs('remote-arrival');
  await render('handoffs');
  await waitFor(() => assert(bodyText().includes('No active handoffs.'), 'initial empty queue missing'));
  await waitFor(() => assert(bodyText().includes('call-remote'), 'remote handoff did not arrive by polling'), 7_000);
  return { queueRequests: [...queueRequests], hasRemote: bodyText().includes('call-remote') };
}

async function runClaimRemoval() {
  resetHandoffs('claim-removal');
  await render('handoffs');
  await waitFor(() => assert(bodyText().includes('call-claim'), 'claim handoff missing'));
  buttonNamed('Claim').click();
  await waitFor(() => assert(bodyText().includes('Claimed handoff media'), 'claimed panel missing'));
  claimRemovalRemoteRemoved = true;
  assert(queryClient, 'query client was not mounted');
  await queryClient.refetchQueries({ queryKey: ['calls', 'handoffs', 'est-a'] });
  await waitFor(() => assert(bodyText().includes('No active handoffs.'), 'claimed item was not removed from queue'));
  return { sessionPosts, claimPosts, queueRequests: [...queueRequests] };
}

async function runExpiryRemoval() {
  resetHandoffs('expiry-removal');
  await render('handoffs');
  await waitFor(() => assert(bodyText().includes('call-expiry'), 'expiring handoff missing'));
  await waitFor(() => assert(bodyText().includes('No active handoffs.'), 'expired handoff was not removed by polling'), 7_000);
  return { queueRequests: [...queueRequests], removed: bodyText().includes('No active handoffs.') };
}

async function runTransientRecovery() {
  resetHandoffs('transient-recovery');
  await render('handoffs');
  await waitFor(() => assert(bodyText().includes('call-recovered'), 'queue did not recover after transient failure'), 7_000);
  return { queueRequests: [...queueRequests], recovered: bodyText().includes('call-recovered') };
}

async function runPermanentQueueStop() {
  resetHandoffs('permanent-forbidden');
  await render('handoffs');
  await waitFor(() =>
    assert(
      bodyText().includes('Handoff queue unavailable: API Error: 403 Forbidden'),
      `permanent queue error was not visible. Body: ${bodyText()}`
    )
  );
  const requestsAtError = queueRequests.length;
  await sleep(5_500);
  return {
    queueRequests: [...queueRequests],
    requestsAtError,
    requestsAfterRefetchWindow: queueRequests.length,
    visibleError: bodyText().includes('Handoff queue unavailable: API Error: 403 Forbidden'),
  };
}

async function runTenantSwitchUnmount() {
  resetHandoffs('tenant-switch');
  await render('handoffs');
  await waitFor(() => assert(bodyText().includes('call-est-a'), 'tenant A queue missing'));
  buttonNamed('Switch tenant').click();
  await waitFor(() => assert(bodyText().includes('call-est-b'), 'tenant B queue missing after switch'));
  const requestsAtUnmount = queueRequests.length;
  root?.unmount();
  root = null;
  await sleep(5_500);
  return {
    queueRequests: [...queueRequests],
    requestsAtUnmount,
    requestsAfterUnmount: queueRequests.length,
  };
}

async function runCampaignReadback() {
  campaignStatus = 'running';
  campaignListRequests = 0;
  campaignPausePosts = 0;
  campaignResumePosts = 0;
  installFetchMock();
  await render('campaigns');
  await waitFor(() => assert(bodyText().includes('running'), 'initial running campaign missing'));
  buttonNamed('Pause').click();
  await waitFor(() => assert(bodyText().includes('paused'), 'pause did not refetch list state'));
  buttonNamed('Resume').click();
  await waitFor(() => assert(bodyText().includes('running'), 'resume did not refetch list state'));
  return { campaignListRequests, campaignPausePosts, campaignResumePosts, status: campaignStatus };
}

async function runOperatorStateRegressionTest() {
  return {
    remoteArrival: await runRemoteArrival(),
    claimRemoval: await runClaimRemoval(),
    expiryRemoval: await runExpiryRemoval(),
    transientRecovery: await runTransientRecovery(),
    permanentQueueStop: await runPermanentQueueStop(),
    tenantSwitchUnmount: await runTenantSwitchUnmount(),
    campaignReadback: await runCampaignReadback(),
  };
}

window.runOperatorStateRegressionTest = runOperatorStateRegressionTest;
