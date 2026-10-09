import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import { config } from '../src/config';
import { AuthProvider, useAuth } from '../src/contexts';
import { useSSE } from '../src/api/hooks/useSSE';
import {
  callKeys,
  useCall,
  useCallRecording,
  useCalls,
  useCallTranscript,
  useHandoffQueue,
} from '../src/api/hooks/useCalls';
import { useAgents, agentKeys } from '../src/api/hooks/useAgents';
import { dashboardKeys, useAgentUtilization, useCallVolume, useKPIs } from '../src/api/hooks/useDashboard';
import { callsApi } from '../src/api/services/calls';
import type { EstablishmentMembership, SSEEvent, CallStartedEvent } from '../src/api/types';

type Channel = 'calls' | 'dashboard' | 'agents' | 'all';

type ProbeProps = {
  channels: Channel[];
  enabled: boolean;
  callbackLabel: string;
  observeServerState: boolean;
};

type TicketRequest = {
  establishmentId: string | null;
  body: unknown;
  authorization: string | null;
};

type TicketFailure = {
  status: number;
  statusText: string;
};

type EventSourceRecord = {
  url: string;
  source: MockEventSource;
};

type TestControls = {
  setCurrentEstablishment?: (establishment: EstablishmentMembership) => void;
  reconnect?: () => void;
  auth?: ReturnType<typeof useAuth>;
};

type MutableSSEConfig = {
  enableMockData: boolean;
  sseReconnectDelay: number;
};

const estA: EstablishmentMembership = {
  establishment_id: 'est-a',
  establishment_name: 'Establishment A',
  role: 'admin',
};

const estB: EstablishmentMembership = {
  establishment_id: 'est-b',
  establishment_name: 'Establishment B',
  role: 'operator',
};

const controls: TestControls = {};
const ticketRequests: TicketRequest[] = [];
const eventSources: EventSourceRecord[] = [];
const callbackLog: string[] = [];
const invalidationLog: unknown[] = [];
const dataRequestLog: string[] = [];
const originalConfig = {
  enableMockData: config.enableMockData,
  sseReconnectDelay: config.sseReconnectDelay,
};
let ticketSequence = 0;
let root: Root | null = null;
let queryClient: QueryClient | null = null;
let memberships: EstablishmentMembership[] = [estA, estB];
let defaultEstablishmentId: string | null = estA.establishment_id;
let ticketFailures: TicketFailure[] = [];
let currentProps: ProbeProps = {
  channels: ['calls'],
  enabled: true,
  callbackLabel: 'initial',
  observeServerState: false,
};
let pendingTicket:
  | {
      resolve: (value: Response) => void;
    }
  | null = null;
let delayNextTicket = false;
let delayInitialSelectedArtifacts = false;
let pendingInitialArtifactResponses: Array<{
  kind: 'transcript' | 'recording';
  resolve: () => void;
}> = [];
let delayNextMe = false;
let pendingMe: { resolve: () => void } | null = null;

const selectedCallId = 'call-observed';
const foreignCallId = 'call-foreign';

type FakeCallState = {
  status: string;
  transcriptText: string | null;
  recordingUrl: string | null;
  handoffStatus: string;
  totalCalls: number;
  volumeValue: number;
  agentName: string;
  utilizationCalls: number;
};

const defaultServerState: Record<string, FakeCallState> = {
  [estA.establishment_id]: {
    status: 'in_progress',
    transcriptText: null,
    recordingUrl: null,
    handoffStatus: 'queued',
    totalCalls: 1,
    volumeValue: 1,
    agentName: 'Agent A1',
    utilizationCalls: 1,
  },
  [estB.establishment_id]: {
    status: 'in_progress',
    transcriptText: 'Foreign initial transcript',
    recordingUrl: 'https://recordings.example/foreign-initial.mp3',
    handoffStatus: 'queued',
    totalCalls: 10,
    volumeValue: 10,
    agentName: 'Agent B1',
    utilizationCalls: 10,
  },
};
let serverState: Record<string, FakeCallState> = structuredClone(defaultServerState);

class MockEventSource extends EventTarget {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;

  readonly url: string;
  onopen: ((event: Event) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  closed = false;
  readyState = MockEventSource.CONNECTING;
  withCredentials = false;
  readonly CONNECTING = MockEventSource.CONNECTING;
  readonly OPEN = MockEventSource.OPEN;
  readonly CLOSED = MockEventSource.CLOSED;

  constructor(url: string | URL, eventSourceInitDict?: EventSourceInit) {
    super();
    this.url = String(url);
    this.withCredentials = eventSourceInitDict?.withCredentials ?? false;
    eventSources.push({ url: this.url, source: this });
    queueMicrotask(() => {
      if (!this.closed) {
        this.readyState = MockEventSource.OPEN;
        this.onopen?.(new Event('open'));
      }
    });
  }

  close() {
    this.closed = true;
    this.readyState = MockEventSource.CLOSED;
  }

  emit(type: string, payload: unknown) {
    const event = new MessageEvent(type, {
      data: JSON.stringify({ type, data: payload }),
    });
    this.dispatchEvent(event);
    if (type === 'message') {
      this.onmessage?.(event);
    }
  }

  fail() {
    this.onerror?.(new Event('error'));
  }
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

function errorResponse(status: number, statusText: string): Response {
  return new Response(JSON.stringify({ detail: statusText }), {
    status,
    statusText,
    headers: { 'Content-Type': 'application/json' },
  });
}

function resetHarnessState() {
  unmount();
  window.localStorage.clear();
  ticketRequests.length = 0;
  eventSources.length = 0;
  callbackLog.length = 0;
  invalidationLog.length = 0;
  dataRequestLog.length = 0;
  ticketSequence = 0;
  pendingTicket = null;
  delayNextTicket = false;
  delayInitialSelectedArtifacts = false;
  pendingInitialArtifactResponses = [];
  delayNextMe = false;
  pendingMe = null;
  ticketFailures = [];
  memberships = [estA, estB];
  defaultEstablishmentId = estA.establishment_id;
  currentProps = {
    channels: ['calls'],
    enabled: true,
    callbackLabel: 'initial',
    observeServerState: false,
  };
  serverState = structuredClone(defaultServerState);
  const mutableConfig = config as unknown as MutableSSEConfig;
  mutableConfig.enableMockData = originalConfig.enableMockData;
  mutableConfig.sseReconnectDelay = originalConfig.sseReconnectDelay;
}

function installMocks(options: {
  memberships?: EstablishmentMembership[];
  defaultEstablishmentId?: string | null;
  ticketFailures?: TicketFailure[];
  sseReconnectDelay?: number;
} = {}) {
  resetHarnessState();
  memberships = options.memberships ?? memberships;
  defaultEstablishmentId = options.defaultEstablishmentId ?? defaultEstablishmentId;
  ticketFailures = [...(options.ticketFailures ?? [])];
  if (options.sseReconnectDelay !== undefined) {
    (config as unknown as MutableSSEConfig).sseReconnectDelay = options.sseReconnectDelay;
  }
  window.localStorage.setItem('access_token', 'browser-test-access-token');
  window.EventSource = MockEventSource as typeof EventSource;
  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    const method = init?.method ?? 'GET';

    if (url.pathname === '/api/v1/auth/me') {
      const response = jsonResponse({
        user: {
          id: 'user-1',
          email: 'test@example.com',
          is_active: true,
          default_establishment_id: defaultEstablishmentId,
          created_at: '2026-09-05T00:00:00.000Z',
        },
        memberships,
      });
      if (delayNextMe) {
        delayNextMe = false;
        return new Promise<Response>((resolve) => {
          pendingMe = { resolve: () => resolve(response) };
        });
      }
      return response;
    }

    if (method === 'GET' && url.pathname === '/api/v1/calls') {
      const establishmentId = url.searchParams.get('establishment_id') ?? estA.establishment_id;
      dataRequestLog.push(`calls:list:${establishmentId}`);
      return jsonResponse({
        items: [callPayload(establishmentId, callIdForEstablishment(establishmentId))],
        total: 1,
      });
    }

    if (method === 'GET' && /^\/api\/v1\/calls\/[^/]+$/.test(url.pathname)) {
      const pathParts = url.pathname.split('/');
      const callId = pathParts[pathParts.length - 1] ?? selectedCallId;
      const establishmentId = establishmentForCall(callId);
      dataRequestLog.push(`calls:detail:${establishmentId}:${callId}`);
      return jsonResponse(callPayload(establishmentId, callId));
    }

    if (method === 'GET' && /^\/api\/v1\/calls\/[^/]+\/transcript$/.test(url.pathname)) {
      const pathParts = url.pathname.split('/');
      const callId = pathParts[pathParts.length - 2] ?? selectedCallId;
      const establishmentId = establishmentForCall(callId);
      dataRequestLog.push(`calls:transcript:${establishmentId}:${callId}`);
      const response = jsonResponse(transcriptPayload(establishmentId, callId));
      if (delayInitialSelectedArtifacts && callId === selectedCallId) {
        return new Promise<Response>((resolve) => {
          pendingInitialArtifactResponses.push({
            kind: 'transcript',
            resolve: () => resolve(response),
          });
        });
      }
      return response;
    }

    if (method === 'GET' && /^\/api\/v1\/calls\/[^/]+\/recording$/.test(url.pathname)) {
      const pathParts = url.pathname.split('/');
      const callId = pathParts[pathParts.length - 2] ?? selectedCallId;
      const establishmentId = establishmentForCall(callId);
      dataRequestLog.push(`calls:recording:${establishmentId}:${callId}`);
      const response = jsonResponse(recordingPayload(establishmentId, callId));
      if (delayInitialSelectedArtifacts && callId === selectedCallId) {
        return new Promise<Response>((resolve) => {
          pendingInitialArtifactResponses.push({
            kind: 'recording',
            resolve: () => resolve(response),
          });
        });
      }
      return response;
    }

    if (method === 'GET' && url.pathname === '/api/v1/calls/handoffs/queue') {
      const establishmentId = url.searchParams.get('establishment_id') ?? estA.establishment_id;
      dataRequestLog.push(`calls:handoffs:${establishmentId}`);
      return jsonResponse({
        items: [handoffPayload(establishmentId)],
      });
    }

    if (method === 'GET' && url.pathname === '/api/v1/dashboard/kpis') {
      const establishmentId = url.searchParams.get('establishment_id') ?? estA.establishment_id;
      dataRequestLog.push(`dashboard:kpis:${establishmentId}`);
      const state = stateForEstablishment(establishmentId);
      return jsonResponse({
        total_calls: { value: state.totalCalls, change: 0, trend: 'stable' },
        active_calls: { value: state.status === 'in_progress' ? 1 : 0, change: 0, trend: 'stable' },
        avg_call_duration: { value: 0, change: 0, trend: 'stable' },
        calls_per_day: { value: state.totalCalls, change: 0, trend: 'stable' },
        period_start: '2026-09-05T00:00:00.000Z',
        period_end: '2026-09-05T01:00:00.000Z',
      });
    }

    if (method === 'GET' && url.pathname === '/api/v1/dashboard/call-volume') {
      const establishmentId = url.searchParams.get('establishment_id') ?? estA.establishment_id;
      dataRequestLog.push(`dashboard:call-volume:${establishmentId}`);
      return jsonResponse([
        {
          timestamp: '2026-09-05T00:00:00.000Z',
          value: stateForEstablishment(establishmentId).volumeValue,
        },
      ]);
    }

    if (method === 'GET' && url.pathname === '/api/v1/dashboard/agent-utilization') {
      dataRequestLog.push('dashboard:agent-utilization:global');
      const state = stateForEstablishment(estA.establishment_id);
      return jsonResponse([
        {
          agent_id: 'agent-a',
          agent_name: state.agentName,
          status: 'online',
          calls_today: state.utilizationCalls,
          utilization_percent: 50,
        },
      ]);
    }

    const agentsMatch = url.pathname.match(/^\/api\/v1\/establishments\/([^/]+)\/agents$/);
    if (method === 'GET' && agentsMatch) {
      const establishmentId = agentsMatch[1];
      dataRequestLog.push(`agents:list:${establishmentId}`);
      return jsonResponse({
        items: [
          {
            id: `agent-${establishmentId}`,
            establishment_id: establishmentId,
            name: stateForEstablishment(establishmentId).agentName,
            created_at: '2026-09-05T00:00:00.000Z',
          },
        ],
      });
    }

    if (url.pathname === '/api/v1/events/tickets') {
      ticketSequence += 1;
      ticketRequests.push({
        establishmentId: url.searchParams.get('establishment_id'),
        body: JSON.parse(String(init?.body ?? '{}')),
        authorization: init?.headers instanceof Headers
          ? init.headers.get('Authorization')
          : null,
      });

      const failure = ticketFailures.shift();
      if (failure) {
        return errorResponse(failure.status, failure.statusText);
      }

      const response = jsonResponse({
        ticket: `ticket-${ticketSequence}`,
        expires_at: '2026-09-05T00:01:00.000Z',
        channels: JSON.parse(String(init?.body ?? '{}')).channels ?? ['all'],
      });

      if (delayNextTicket) {
        delayNextTicket = false;
        return new Promise<Response>((resolve) => {
          pendingTicket = { resolve };
        });
      }

      return response;
    }

    return new Response(`Unexpected request: ${url.toString()}`, { status: 500 });
  };
}

function stateForEstablishment(establishmentId: string): FakeCallState {
  return serverState[establishmentId] ?? serverState[estA.establishment_id];
}

function callIdForEstablishment(establishmentId: string): string {
  return establishmentId === estB.establishment_id ? foreignCallId : selectedCallId;
}

function establishmentForCall(callId: string): string {
  return callId === foreignCallId ? estB.establishment_id : estA.establishment_id;
}

function callPayload(establishmentId: string, callId: string) {
  const state = stateForEstablishment(establishmentId);
  return {
    call_id: callId,
    provider: 'fake',
    channel: 'browser',
    establishment_id: establishmentId,
    status: state.status,
    direction: 'outbound',
    from_e164: '+15550000001',
    to_e164: '+15550000002',
    started_at: '2026-09-05T00:00:00.000Z',
    ended_at: state.status === 'completed' ? '2026-09-05T00:05:00.000Z' : null,
    duration_seconds: state.status === 'completed' ? 300 : null,
    artifacts: {
      transcript: state.transcriptText ? 'available' : 'pending',
      recording: state.recordingUrl ? 'available' : 'pending',
      post_call: 'pending',
    },
  };
}

function transcriptPayload(establishmentId: string, callId: string) {
  const text = stateForEstablishment(establishmentId).transcriptText;
  return {
    call_id: callId,
    items: text
      ? [
          {
            segment_id: `segment-${callId}`,
            speaker: 'caller',
            text,
            started_at: '2026-09-05T00:00:01.000Z',
            ended_at: '2026-09-05T00:00:02.000Z',
            confidence: 0.99,
          },
        ]
      : [],
    is_complete: true,
  };
}

function recordingPayload(establishmentId: string, callId: string) {
  const recordingUrl = stateForEstablishment(establishmentId).recordingUrl;
  return {
    call_id: callId,
    status: recordingUrl ? 'available' : 'pending',
    recording_url: recordingUrl,
    content_type: 'audio/mpeg',
    duration_seconds: recordingUrl ? 300 : null,
    file_size_bytes: recordingUrl ? 12_345 : null,
  };
}

function handoffPayload(establishmentId: string) {
  const state = stateForEstablishment(establishmentId);
  return {
    handoff_id: `handoff-${establishmentId}`,
    call_id: callIdForEstablishment(establishmentId),
    establishment_id: establishmentId,
    status: state.handoffStatus,
    mode: 'warm_browser',
    fallback_mode: 'none',
    created_at: '2026-09-05T00:00:00.000Z',
    expires_at: '2026-09-05T00:10:00.000Z',
    trace_id: `trace-${establishmentId}`,
  };
}

function ObservedServerState() {
  const calls = useCalls({ status: 'in_progress' });
  const call = useCall(selectedCallId);
  const transcript = useCallTranscript(selectedCallId);
  const recording = useCallRecording(selectedCallId);
  const handoffs = useHandoffQueue(estA.establishment_id);
  const kpis = useKPIs();
  const callVolume = useCallVolume('24h');
  const agents = useAgents();
  const utilization = useAgentUtilization();
  const foreignList = useQuery({
    queryKey: callKeys.list({ establishment_id: estB.establishment_id, status: 'in_progress' }),
    queryFn: () => callsApi.list({ establishment_id: estB.establishment_id, status: 'in_progress' }),
  });
  const foreignCall = useQuery({
    queryKey: callKeys.detail(foreignCallId, estB.establishment_id),
    queryFn: () => callsApi.get(foreignCallId),
  });
  const foreignTranscript = useQuery({
    queryKey: callKeys.transcript(foreignCallId, estB.establishment_id),
    queryFn: () => callsApi.getTranscript(foreignCallId),
  });
  const foreignRecording = useQuery({
    queryKey: callKeys.recording(foreignCallId, estB.establishment_id),
    queryFn: () => callsApi.getRecording(foreignCallId),
  });
  const foreignKpis = useQuery({
    queryKey: [...dashboardKeys.kpis(), estB.establishment_id] as const,
    queryFn: async () => {
      dataRequestLog.push(`foreign:kpis:${estB.establishment_id}`);
      return { tenant: estB.establishment_id };
    },
  });
  const foreignAgents = useQuery({
    queryKey: agentKeys.list(estB.establishment_id),
    queryFn: async () => {
      dataRequestLog.push(`foreign:agents:${estB.establishment_id}`);
      return { tenant: estB.establishment_id };
    },
  });

  return (
    <output data-testid="server-state">
      {[
        calls.data?.items[0]?.status,
        call.data?.status,
        transcript.data?.[0]?.text ?? 'no-transcript',
        recording.data?.recording_url ?? 'no-recording',
        handoffs.data?.items[0]?.status,
        kpis.data?.find((item) => item.label === 'Total calls')?.value,
        callVolume.data?.[0]?.value,
        agents.data?.items[0]?.name,
        utilization.data?.[0]?.calls_today,
        foreignList.data?.items[0]?.status,
        foreignCall.data?.status,
        foreignTranscript.data?.[0]?.text,
        foreignRecording.data?.recording_url,
        foreignKpis.data?.tenant,
        foreignAgents.data?.tenant,
      ].join('|')}
    </output>
  );
}

function Probe(props: ProbeProps) {
  const auth = useAuth();
  const { currentEstablishment, setCurrentEstablishment } = auth;
  const sse = useSSE({
    channels: props.channels,
    enabled: props.enabled,
    onEvent: (event: SSEEvent) => {
      callbackLog.push(`${props.callbackLabel}:event:${event.type}`);
    },
    onCallStarted: (event: CallStartedEvent) => {
      callbackLog.push(`${props.callbackLabel}:call:${event.call_id}`);
    },
  });

  useEffect(() => {
    controls.setCurrentEstablishment = setCurrentEstablishment;
    controls.reconnect = sse.reconnect;
    controls.auth = auth;
  }, [auth, setCurrentEstablishment, sse.reconnect]);

  return (
    <div data-testid="probe">
      {currentEstablishment?.establishment_id ?? 'no-establishment'}
      {props.observeServerState && <ObservedServerState />}
    </div>
  );
}

function render(nextProps: Partial<ProbeProps> = {}) {
  currentProps = { ...currentProps, ...nextProps };
  if (!queryClient) {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    const originalInvalidateQueries = queryClient.invalidateQueries.bind(queryClient);
    queryClient.invalidateQueries = ((filters, options) => {
      invalidationLog.push(filters?.queryKey ?? null);
      return originalInvalidateQueries(filters, options);
    }) as typeof queryClient.invalidateQueries;
  }
  if (!root) {
    root = createRoot(document.getElementById('root') as HTMLElement);
  }
  root.render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <AuthProvider>
          <Probe {...currentProps} />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

function unmount() {
  root?.unmount();
  root = null;
  queryClient = null;
  controls.setCurrentEstablishment = undefined;
  controls.reconnect = undefined;
  controls.auth = undefined;
}

function waitFor(assertion: () => void, timeoutMs = 5000): Promise<void> {
  const startedAt = performance.now();
  return new Promise((resolve, reject) => {
    const check = () => {
      try {
        assertion();
        resolve();
      } catch (error) {
        if (performance.now() - startedAt >= timeoutMs) {
          reject(error);
          return;
        }
        setTimeout(check, 20);
      }
    };
    check();
  });
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

function assertEqual<T>(actual: T, expected: T, message: string) {
  if (actual !== expected) {
    throw new Error(`${message}; expected ${String(expected)}, got ${String(actual)}`);
  }
}

async function nextTick() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function wait(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runSSEHookRegressionTest() {
  installMocks();
  render();

  await waitFor(() => assertEqual(ticketRequests.length, 1, 'initial ticket request'));
  await waitFor(() => assertEqual(eventSources.length, 1, 'initial EventSource connection'));

  assertEqual(ticketRequests[0].establishmentId, estA.establishment_id, 'initial ticket tenant');
  assertEqual(ticketRequests[0].authorization, 'Bearer browser-test-access-token', 'ticket auth header');
  assertEqual(eventSources[0].url, 'http://localhost:8000/api/v1/events/stream?ticket=ticket-1', 'opaque ticket stream URL');

  for (let index = 0; index < 8; index += 1) {
    render({
      channels: ['calls'],
      callbackLabel: `rerender-${index}`,
    });
    await nextTick();
  }

  assertEqual(ticketRequests.length, 1, 'unrelated rerenders do not request tickets');
  assertEqual(eventSources.length, 1, 'unrelated rerenders do not reconnect EventSource');

  eventSources[0].source.emit('call.started', { call_id: 'call-latest' });
  await waitFor(() => {
    assert(
      callbackLog.includes('rerender-7:event:call.started'),
      'latest onEvent callback was not used'
    );
    assert(
      callbackLog.includes('rerender-7:call:call-latest'),
      'latest onCallStarted callback was not used'
    );
  });

  controls.setCurrentEstablishment?.(estB);
  await waitFor(() => assertEqual(ticketRequests.length, 2, 'tenant switch ticket request'));
  await waitFor(() => assertEqual(eventSources.length, 2, 'tenant switch EventSource reconnect'));
  assert(eventSources[0].source.closed, 'old EventSource was not closed on tenant switch');
  assertEqual(ticketRequests[1].establishmentId, estB.establishment_id, 'tenant switch ticket tenant');
  assertEqual(eventSources[1].url, 'http://localhost:8000/api/v1/events/stream?ticket=ticket-2', 'tenant switch stream URL');
  const callbackCount = callbackLog.length;
  eventSources[0].source.emit('call.started', { call_id: 'stale-typed' });
  eventSources[0].source.emit('message', { call_id: 'stale-generic' });
  assertEqual(callbackLog.length, callbackCount, 'stale source callbacks must be inert');

  delayNextTicket = true;
  controls.setCurrentEstablishment?.(estA);
  await waitFor(() => assertEqual(ticketRequests.length, 3, 'delayed stale ticket request'));
  unmount();
  pendingTicket?.resolve(jsonResponse({
    ticket: 'ticket-stale',
    expires_at: '2026-09-05T00:01:00.000Z',
    channels: ['calls'],
  }));
  pendingTicket = null;
  await nextTick();
  await nextTick();
  assertEqual(eventSources.length, 2, 'stale unmounted ticket must not create EventSource');

  render({
    channels: ['calls'],
    callbackLabel: 'retry',
    enabled: true,
  });
  await waitFor(() => assertEqual(ticketRequests.length, 4, 'remount ticket request'));
  await waitFor(() => assertEqual(eventSources.length, 3, 'remount EventSource connection'));
  eventSources[2].source.fail();
  await waitFor(() => assert(eventSources[2].source.closed, 'errored EventSource was not closed'));
  await waitFor(() => assertEqual(ticketRequests.length, 5, 'error retry ticket request'), 4000);
  await waitFor(() => assertEqual(eventSources.length, 4, 'error retry EventSource reconnect'));
  assertEqual(ticketRequests[4].establishmentId, estA.establishment_id, 'retry ticket tenant');

  unmount();

  return {
    ticketRequests,
    eventSourceUrls: eventSources.map((entry) => entry.url),
    closedStates: eventSources.map((entry) => entry.source.closed),
    callbackLog,
  };
}

async function runSSECallCompletionInvalidationTest() {
  installMocks();
  delayInitialSelectedArtifacts = true;
  render({ observeServerState: true });

  await waitFor(() => assertEqual(eventSources.length, 1, 'initial EventSource connection'));
  await waitFor(() => {
    assert(
      document
        .querySelector('[data-testid="server-state"]')
        ?.textContent?.includes('in_progress|in_progress'),
      'initial server state rendered'
    );
  });
  await waitFor(() => {
    const pendingKinds = pendingInitialArtifactResponses.map((entry) => entry.kind).sort().join(',');
    assertEqual(pendingKinds, 'recording,transcript', 'initial selected artifact requests pending');
  });
  serverState[estA.establishment_id] = {
    ...serverState[estA.establishment_id],
    status: 'completed',
    transcriptText: 'Recovered terminal transcript',
    recordingUrl: 'https://recordings.example/terminal.mp3',
    handoffStatus: 'cancelled',
    totalCalls: 3,
    volumeValue: 3,
  };

  dataRequestLog.length = 0;
  eventSources[0].source.emit('call.completed', { call_id: selectedCallId });
  delayInitialSelectedArtifacts = false;
  const pendingTranscript = pendingInitialArtifactResponses.find(
    (entry) => entry.kind === 'transcript'
  );
  assert(pendingTranscript, 'pending initial transcript request missing');
  pendingInitialArtifactResponses = pendingInitialArtifactResponses.filter(
    (entry) => entry !== pendingTranscript
  );
  pendingTranscript.resolve();

  await waitFor(() => {
    const text = document.querySelector('[data-testid="server-state"]')?.textContent ?? '';
    assert(
      text.includes('completed|completed|Recovered terminal transcript|no-recording'),
      `terminal event must replay transcript without waiting for recording; text=${text}; dataRequestLog=${dataRequestLog.join(',')}; invalidationLog=${JSON.stringify(invalidationLog)}`
    );
    assert(
      !dataRequestLog.includes('calls:recording:est-a:call-observed'),
      `recording replay must wait for its own initial response; dataRequestLog=${dataRequestLog.join(',')}`
    );
  });

  for (const pending of pendingInitialArtifactResponses.splice(0)) {
    pending.resolve();
  }

  await waitFor(() => {
    const text = document.querySelector('[data-testid="server-state"]')?.textContent ?? '';
    assert(
      text.includes('completed|completed|Recovered terminal transcript|https://recordings.example/terminal.mp3|cancelled|3|3'),
      `terminal event must refresh selected rendered observers; text=${text}; dataRequestLog=${dataRequestLog.join(',')}; invalidationLog=${JSON.stringify(invalidationLog)}`
    );
  });

  unmount();

  return { dataRequestLog };
}

async function runSSEUnmountedInitialReplayRegressionTest() {
  installMocks();
  delayInitialSelectedArtifacts = true;
  render({ observeServerState: true });

  await waitFor(() => assertEqual(eventSources.length, 1, 'initial EventSource connection'));
  await waitFor(() => {
    const pendingKinds = pendingInitialArtifactResponses.map((entry) => entry.kind).sort().join(',');
    assertEqual(pendingKinds, 'recording,transcript', 'initial selected artifact requests pending');
  });
  serverState[estA.establishment_id] = {
    ...serverState[estA.establishment_id],
    status: 'completed',
    transcriptText: 'Unmounted terminal transcript',
    recordingUrl: 'https://recordings.example/unmounted-terminal.mp3',
  };

  dataRequestLog.length = 0;
  eventSources[0].source.emit('call.completed', { call_id: selectedCallId });
  unmount();
  delayInitialSelectedArtifacts = false;
  for (const pending of pendingInitialArtifactResponses.splice(0)) {
    pending.resolve();
  }
  await wait(100);

  return {
    artifactReplays: dataRequestLog.filter(
      (entry) =>
        entry === 'calls:transcript:est-a:call-observed' ||
        entry === 'calls:recording:est-a:call-observed'
    ),
    dataRequestLog,
    closedStates: eventSources.map((entry) => entry.source.closed),
  };
}

async function runSSETicketFailureRegressionTest() {
  const outcomes: Record<string, unknown> = {};

  installMocks({
    ticketFailures: [{ status: 503, statusText: 'Service Unavailable' }],
    sseReconnectDelay: 25,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 1, 'transient failure ticket request'));
  await waitFor(() => assertEqual(eventSources.length, 1, 'transient failure retry EventSource'), 1000);
  outcomes.transient = {
    ticketRequests: ticketRequests.length,
    eventSourceUrls: eventSources.map((entry) => entry.url),
  };

  installMocks({
    ticketFailures: [{ status: 401, statusText: 'Unauthorized' }],
    sseReconnectDelay: 25,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 1, '401 ticket request'));
  await wait(config.sseReconnectDelay + 50);
  outcomes.unauthorized = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };

  installMocks({
    ticketFailures: [{ status: 403, statusText: 'Forbidden' }],
    sseReconnectDelay: 25,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 1, '403 ticket request'));
  await wait(config.sseReconnectDelay + 50);
  outcomes.forbidden = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };

  for (const status of [400, 404, 422]) {
    installMocks({
      ticketFailures: [{ status, statusText: `Permanent ${status}` }],
      sseReconnectDelay: 25,
    });
    render();
    await waitFor(() => assertEqual(ticketRequests.length, 1, `${status} ticket request`));
    await wait(config.sseReconnectDelay + 50);
    outcomes[`permanent${status}`] = {
      ticketRequests: ticketRequests.length,
      eventSourceCount: eventSources.length,
    };
  }

  installMocks({ memberships: [], defaultEstablishmentId: null });
  render();
  await wait(100);
  outcomes.noTenant = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };

  installMocks();
  render({ enabled: false });
  await wait(100);
  outcomes.disabled = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };

  installMocks();
  (config as unknown as { enableMockData: boolean }).enableMockData = true;
  render();
  await wait(100);
  outcomes.mock = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };
  (config as unknown as { enableMockData: boolean }).enableMockData = false;

  unmount();

  return outcomes;
}

async function runSSEAdvancedTicketRetryRegressionTest() {
  const outcomes: Record<string, unknown> = {};

  installMocks({
    ticketFailures: [
      { status: 503, statusText: 'Service Unavailable' },
      { status: 503, statusText: 'Service Unavailable' },
      { status: 503, statusText: 'Service Unavailable' },
      { status: 503, statusText: 'Service Unavailable' },
    ],
    sseReconnectDelay: 25,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 4, 'exhausted retry attempts'), 1000);
  await wait(250);
  outcomes.exhausted = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };
  controls.reconnect?.();
  await waitFor(() => assertEqual(ticketRequests.length, 5, 'manual reconnect after exhaustion'), 1000);
  await waitFor(() => assertEqual(eventSources.length, 1, 'manual reconnect EventSource'), 1000);
  outcomes.manualReconnect = {
    ticketRequests: ticketRequests.length,
    eventSourceUrls: eventSources.map((entry) => entry.url),
  };

  installMocks({
    ticketFailures: [{ status: 503, statusText: 'Service Unavailable' }],
    sseReconnectDelay: 120,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 1, 'tenant timer initial request'));
  controls.setCurrentEstablishment?.(estB);
  await waitFor(() => assertEqual(ticketRequests.length, 2, 'tenant switch supersedes pending retry'));
  await wait(config.sseReconnectDelay + 80);
  outcomes.tenantSwitch = {
    ticketRequests: ticketRequests.length,
    tenantRequests: ticketRequests.map((request) => request.establishmentId),
    eventSourceUrls: eventSources.map((entry) => entry.url),
  };

  installMocks({
    ticketFailures: [{ status: 503, statusText: 'Service Unavailable' }],
    sseReconnectDelay: 80,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 1, 'disable timer initial request'));
  render({ enabled: false });
  await wait(config.sseReconnectDelay + 80);
  outcomes.disable = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };

  installMocks({
    ticketFailures: [{ status: 503, statusText: 'Service Unavailable' }],
    sseReconnectDelay: 80,
  });
  render();
  await waitFor(() => assertEqual(ticketRequests.length, 1, 'unmount timer initial request'));
  unmount();
  await wait(config.sseReconnectDelay + 80);
  outcomes.unmount = {
    ticketRequests: ticketRequests.length,
    eventSourceCount: eventSources.length,
  };

  unmount();

  return outcomes;
}

async function runSSEReconnectReconciliationRegressionTest() {
  installMocks({ sseReconnectDelay: 25 });
  render({ channels: ['calls', 'dashboard'] });

  await waitFor(() => assertEqual(eventSources.length, 1, 'initial EventSource connection'));
  await waitFor(() => assertEqual(eventSources[0].source.readyState, MockEventSource.OPEN, 'initial EventSource open'));
  dataRequestLog.length = 0;

  eventSources[0].source.fail();
  await waitFor(() => assert(eventSources[0].source.closed, 'errored EventSource closed'));
  await waitFor(() => assertEqual(eventSources.length, 2, 'reconnected EventSource'), 1000);
  await waitFor(() => assertEqual(eventSources[1].source.readyState, MockEventSource.OPEN, 'reconnected EventSource open'));

  controls.setCurrentEstablishment?.(estB);
  await waitFor(() => assertEqual(eventSources.length, 3, 'tenant switch EventSource'));
  await waitFor(() => assertEqual(eventSources[2].source.readyState, MockEventSource.OPEN, 'tenant switch EventSource open'));
  dataRequestLog.length = 0;

  eventSources[1].source.onopen?.(new Event('open'));
  await nextTick();
  assertEqual(dataRequestLog.length, 0, 'stale old-tenant onopen must not refetch observed queries');

  unmount();

  return {
    ticketTenants: ticketRequests.map((request) => request.establishmentId),
    staleOnOpenRefetches: dataRequestLog,
  };
}

async function runSSERenderedReconnectRecoveryRegressionTest() {
  installMocks({ sseReconnectDelay: 25 });
  render({ channels: ['all'], observeServerState: true });

  const serverOutput = () =>
    document.querySelector('[data-testid="server-state"]')?.textContent ?? '';
  await waitFor(() => {
    const text = serverOutput();
    assert(text.includes('in_progress|in_progress|no-transcript|no-recording|queued|1|1|Agent A1|1'), 'selected initial state rendered');
    assert(text.includes('in_progress|in_progress|Foreign initial transcript|https://recordings.example/foreign-initial.mp3|est-b|est-b'), 'foreign observed state rendered');
  });
  await waitFor(() => assertEqual(eventSources.length, 1, 'initial EventSource connection'));
  await waitFor(() => assertEqual(eventSources[0].source.readyState, MockEventSource.OPEN, 'initial EventSource open'));

  dataRequestLog.length = 0;
  serverState[estA.establishment_id] = {
    status: 'completed',
    transcriptText: 'Recovered transcript after reconnect',
    recordingUrl: 'https://recordings.example/recovered.mp3',
    handoffStatus: 'cancelled',
    totalCalls: 2,
    volumeValue: 2,
    agentName: 'Agent A2',
    utilizationCalls: 2,
  };

  eventSources[0].source.fail();
  await waitFor(() => assert(eventSources[0].source.closed, 'errored EventSource closed'));
  await waitFor(() => assertEqual(eventSources.length, 2, 'reconnected EventSource'), 1000);
  await waitFor(() => assertEqual(eventSources[1].source.readyState, MockEventSource.OPEN, 'reconnected EventSource open'));

  await waitFor(() => {
    const text = serverOutput();
    assert(text.includes('completed|completed|Recovered transcript after reconnect|https://recordings.example/recovered.mp3|cancelled|2|2|Agent A2|2'), 'selected tenant server state recovered through rendered observers');
    assert(text.includes('in_progress|in_progress|Foreign initial transcript|https://recordings.example/foreign-initial.mp3|est-b|est-b'), 'foreign rendered state remained stable');
  });

  const selectedRefetches = [...dataRequestLog];
  for (const expected of [
    `calls:list:${estA.establishment_id}`,
    `calls:detail:${estA.establishment_id}:${selectedCallId}`,
    `calls:transcript:${estA.establishment_id}:${selectedCallId}`,
    `calls:recording:${estA.establishment_id}:${selectedCallId}`,
    `calls:handoffs:${estA.establishment_id}`,
    `dashboard:kpis:${estA.establishment_id}`,
    `dashboard:call-volume:${estA.establishment_id}`,
    `agents:list:${estA.establishment_id}`,
    'dashboard:agent-utilization:global',
  ]) {
    assert(selectedRefetches.includes(expected), `${expected} did not refetch on reconnect`);
  }
  assert(
    selectedRefetches.every((entry) => !entry.includes(estB.establishment_id)),
    `foreign tenant observers refetched: ${selectedRefetches.join(', ')}`
  );

  dataRequestLog.length = 0;
  eventSources[0].source.onopen?.(new Event('open'));
  await nextTick();
  assertEqual(dataRequestLog.length, 0, 'stale EventSource open must not refetch observed queries');

  const renderedState = serverOutput();
  unmount();

  return {
    renderedState,
    selectedRefetches,
    staleOpenRefetches: dataRequestLog,
  };
}

async function runTenantAuthRegressionTest() {
  installMocks();
  render({ enabled: false });
  await waitFor(() => assert(controls.auth?.isAuthenticated, 'auth boot'));
  controls.auth!.setCurrentEstablishment({ ...estB, establishment_id: 'unknown' });
  await nextTick();
  assertEqual(controls.auth!.currentEstablishment?.establishment_id, estA.establishment_id, 'unknown selection rejected');

  queryClient!.setQueryData(['old-tenant-read'], { private: 'A' });
  controls.auth!.setCurrentEstablishment({ ...estB, role: 'admin', establishment_name: 'Spoofed' });
  await waitFor(() => assertEqual(controls.auth!.currentEstablishment?.role, estB.role, 'canonical selected role'));
  assertEqual(controls.auth!.currentEstablishment?.establishment_name, estB.establishment_name, 'canonical selected name');
  assertEqual(queryClient!.getQueryData(['old-tenant-read']), undefined, 'old queries removed');

  let releaseMutation!: () => void;
  const mutation = queryClient!.getMutationCache().build(queryClient!, {
    mutationFn: () => new Promise<void>((resolve) => { releaseMutation = resolve; }),
  });
  const pendingMutation = mutation.execute(undefined);
  await waitFor(() => assertEqual(queryClient!.isMutating(), 1, 'mutation pending'));
  controls.auth!.setCurrentEstablishment(estA);
  await nextTick();
  assertEqual(controls.auth!.currentEstablishment?.establishment_id, estB.establishment_id, 'pending write blocks switch');
  releaseMutation();
  await pendingMutation;
  controls.auth!.setCurrentEstablishment(estA);
  await waitFor(() => assertEqual(controls.auth!.currentEstablishment?.establishment_id, estA.establishment_id, 'switch after write'));

  memberships = [{ ...estA, role: 'viewer', establishment_name: 'Renamed A' }, estB];
  delayNextMe = true;
  const refreshDuringWrite = controls.auth!.refreshUser().then(() => false, () => true);
  await waitFor(() => assert(pendingMe, 'access response held before write'));
  let releaseSecondMutation!: () => void;
  const secondMutation = queryClient!.getMutationCache().build(queryClient!, {
    mutationFn: () => new Promise<void>((resolve) => { releaseSecondMutation = resolve; }),
  });
  const secondWrite = secondMutation.execute(undefined);
  await waitFor(() => assertEqual(queryClient!.isMutating(), 1, 'write began during refresh'));
  pendingMe!.resolve();
  assertEqual(await refreshDuringWrite, true, 'refresh must reject completion during a write');
  assertEqual(queryClient!.isMutating(), 1, 'refresh must not remove pending mutation ownership');
  assertEqual(controls.auth!.currentEstablishment?.role, estA.role, 'access stays unchanged until write settles');
  releaseSecondMutation();
  await secondWrite;
  await controls.auth!.refreshUser();
  await waitFor(() => assertEqual(controls.auth!.currentEstablishment?.role, 'viewer', 'refresh reconciles role'));
  assertEqual(controls.auth!.currentEstablishment?.establishment_name, 'Renamed A', 'refresh reconciles name');
  memberships = [estB];
  await controls.auth!.refreshUser();
  await waitFor(() => assertEqual(controls.auth!.currentEstablishment?.establishment_id, estB.establishment_id, 'revocation chooses authorized fallback'));
  memberships = [];
  await controls.auth!.refreshUser();
  await waitFor(() => assertEqual(controls.auth!.currentEstablishment, null, 'empty memberships clear selection'));
  assertEqual(localStorage.getItem('current_establishment_id'), null, 'empty memberships clear storage');

  installMocks();
  render({ enabled: false });
  await waitFor(() => assert(controls.auth?.isAuthenticated, 'second boot'));
  delayNextMe = true;
  const lateRefresh = controls.auth!.refreshUser();
  await waitFor(() => assert(pendingMe, 'delayed refresh'));
  controls.auth!.logout();
  pendingMe!.resolve();
  await lateRefresh;
  await nextTick();
  assertEqual(controls.auth!.user, null, 'stale refresh cannot restore logout');
  assertEqual(localStorage.getItem('current_establishment_id'), null, 'logout selection remains clear');

  installMocks();
  render({ enabled: false });
  await waitFor(() => assert(controls.auth?.isAuthenticated, 'third boot'));
  delayNextMe = true;
  const delayedRefresh = controls.auth!.refreshUser();
  await waitFor(() => assert(pendingMe, 'delayed pre-switch refresh'));
  controls.auth!.setCurrentEstablishment(estB);
  await waitFor(() => assertEqual(controls.auth!.currentEstablishment?.establishment_id, estB.establishment_id, 'select B while refresh pending'));
  pendingMe!.resolve();
  await delayedRefresh;
  await nextTick();
  assertEqual(controls.auth!.currentEstablishment?.establishment_id, estB.establishment_id, 'refresh preserves newer authorized selection');
  unmount();
  return { passed: true };
}

declare global {
  interface Window {
    runSSEHookRegressionTest: () => Promise<unknown>;
    runSSECallCompletionInvalidationTest: () => Promise<unknown>;
    runSSEUnmountedInitialReplayRegressionTest: () => Promise<unknown>;
    runSSETicketFailureRegressionTest: () => Promise<unknown>;
    runSSEAdvancedTicketRetryRegressionTest: () => Promise<unknown>;
    runSSEReconnectReconciliationRegressionTest: () => Promise<unknown>;
    runSSERenderedReconnectRecoveryRegressionTest: () => Promise<unknown>;
    runTenantAuthRegressionTest: () => Promise<unknown>;
  }
}

window.runSSEHookRegressionTest = runSSEHookRegressionTest;
window.runSSECallCompletionInvalidationTest = runSSECallCompletionInvalidationTest;
window.runSSEUnmountedInitialReplayRegressionTest = runSSEUnmountedInitialReplayRegressionTest;
window.runSSETicketFailureRegressionTest = runSSETicketFailureRegressionTest;
window.runSSEAdvancedTicketRetryRegressionTest = runSSEAdvancedTicketRetryRegressionTest;
window.runSSEReconnectReconciliationRegressionTest = runSSEReconnectReconciliationRegressionTest;
window.runSSERenderedReconnectRecoveryRegressionTest = runSSERenderedReconnectRecoveryRegressionTest;
window.runTenantAuthRegressionTest = runTenantAuthRegressionTest;
