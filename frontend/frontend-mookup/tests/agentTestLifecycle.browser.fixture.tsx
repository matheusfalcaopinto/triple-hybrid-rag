import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider } from '../src/contexts';
import AgentTest from '../src/pages/agents/AgentTest';

type DeferredResponse = {
  resolve: (response: Response) => void;
};

type FakeAgent = {
  id: string;
  establishment_id: string;
  name: string;
  status: string;
  created_at: string;
};

declare global {
  interface Window {
    runAgentTestLifecycleRegressionTest?: () => Promise<{
      routeSwitch: Record<string, unknown>;
      delayedRouteResults: Record<string, unknown>;
      unmountResults: Record<string, unknown>;
      rejections: Record<string, unknown>;
      concurrentCreate: Record<string, unknown>;
      pendingDeadline: Record<string, unknown>;
      recoveryServerError: Record<string, unknown>;
      mediaCleanup: Record<string, unknown>;
      unexpectedRequests: string[];
    }>;
  }
}

const establishmentId = 'est-browser';
const agents: Record<string, FakeAgent> = {
  'agent-a': {
    id: 'agent-a',
    establishment_id: establishmentId,
    name: 'Agent A',
    status: 'active',
    created_at: '2026-09-07T00:00:00.000Z',
  },
  'agent-b': {
    id: 'agent-b',
    establishment_id: establishmentId,
    name: 'Agent B',
    status: 'active',
    created_at: '2026-09-07T00:00:00.000Z',
  },
};

let root: Root | null = null;
let queryClient: QueryClient | null = null;
let navigateTo: ((path: string) => void) | null = null;
let routePath = '/agents/agent-a/test';
let creationAgents: string[] = [];
let turnSimulationIds: string[] = [];
let ticketSimulationIds: string[] = [];
let pendingCreates: Record<string, DeferredResponse[]> = {};
let pendingTurns: Record<string, DeferredResponse[]> = {};
let pendingTickets: Record<string, DeferredResponse[]> = {};
let pendingTurnRecoveryRequests = 0;
let rejectNextCreateFor: string | null = null;
let failNextSimulationGetFor: string | null = null;
let rejectNextTurnFor: string | null = null;
let rejectNextTicketFor: string | null = null;
let unexpectedRequests: string[] = [];
let allUnexpectedRequests: string[] = [];
let unhandledRejections: unknown[] = [];
let fakeSockets: FakeWebSocket[] = [];
let fakePeers: FakePeerConnection[] = [];
let fakeTracks: FakeMediaStreamTrack[] = [];
let streamId = 0;
let mocksInstalled = false;

class FakeMediaStreamTrack {
  readonly id: string;
  stopped = false;

  constructor(id: string) {
    this.id = id;
    fakeTracks.push(this);
  }

  stop() {
    this.stopped = true;
  }
}

class FakeMediaStream {
  readonly id: string;
  private tracks: FakeMediaStreamTrack[];

  constructor(tracks: FakeMediaStreamTrack[] = []) {
    streamId += 1;
    this.id = `stream-${streamId}`;
    this.tracks = tracks;
  }

  getTracks() {
    return [...this.tracks];
  }

  addTrack(track: FakeMediaStreamTrack) {
    this.tracks.push(track);
  }
}

class FakePeerConnection {
  ontrack: ((event: RTCTrackEvent) => void) | null = null;
  onicecandidate: ((event: RTCPeerConnectionIceEvent) => void) | null = null;
  onconnectionstatechange: ((event: Event) => void) | null = null;
  connectionState: RTCPeerConnectionState = 'new';
  signalingState: RTCSignalingState = 'have-local-offer';
  closed = false;

  constructor() {
    fakePeers.push(this);
  }

  addTrack(track: FakeMediaStreamTrack) {
    return { track } as unknown as RTCRtpSender;
  }

  async createOffer() {
    return { type: 'offer' as RTCSdpType, sdp: 'fake-offer-sdp' };
  }

  async createAnswer() {
    return { type: 'answer' as RTCSdpType, sdp: 'fake-answer-sdp' };
  }

  async setLocalDescription() {}

  async setRemoteDescription() {
    this.signalingState = 'stable';
  }

  async addIceCandidate() {}

  close() {
    this.closed = true;
    this.connectionState = 'closed';
  }
}

class FakeWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;

  readonly CONNECTING = FakeWebSocket.CONNECTING;
  readonly OPEN = FakeWebSocket.OPEN;
  readonly CLOSING = FakeWebSocket.CLOSING;
  readonly CLOSED = FakeWebSocket.CLOSED;
  readonly url: string;
  readyState = FakeWebSocket.CONNECTING;
  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  closed = false;

  constructor(url: string | URL) {
    this.url = String(url);
    fakeSockets.push(this);
  }

  send() {}

  close() {
    if (this.readyState === FakeWebSocket.CLOSED) return;
    this.closed = true;
    this.readyState = FakeWebSocket.CLOSED;
  }
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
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
      await sleep(25);
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

function jsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    statusText: init.statusText ?? 'OK',
    headers: { 'Content-Type': 'application/json' },
  });
}

function errorResponse(detail: string, status = 503) {
  return jsonResponse({ detail }, { status, statusText: 'Service Unavailable' });
}

function simulationResponse(agentId: string) {
  return jsonResponse({
    simulation_id: `sim-${agentId}`,
    establishment_id: establishmentId,
    agent_id: agentId,
    agent_version_id: `version-${agentId}`,
    call_id: `call-${agentId}`,
    provider_mode: 'fake',
    status: 'active',
    created_at: '2026-09-07T00:00:00.000Z',
  });
}

function turnResponse(simulationId: string) {
  return jsonResponse({
    turn_id: `turn-${simulationId}`,
    simulation_id: simulationId,
    response_text: `response for ${simulationId}`,
    tool_results: [],
    trace_id: `trace-${simulationId}`,
    created_at: '2026-09-07T00:00:00.000Z',
  });
}

function pendingTurnResponse(simulationId: string) {
  return jsonResponse({
    turn_id: `turn-pending-${simulationId}`,
    simulation_id: simulationId,
    input_text: 'pending deadline body',
    response_text: null,
    tool_results: [],
    trace_id: `trace-pending-${simulationId}`,
    created_at: '2026-09-07T00:00:00.000Z',
    operation_status: 'pending',
    execution_state: 'ready',
    can_submit: false,
    reserved_at: '2026-09-07T00:00:00.000Z',
    deadline_at: '2099-01-01T00:00:00.000Z',
  });
}

function ticketResponse(simulationId: string) {
  return jsonResponse({
    simulation_id: simulationId,
    ticket: `ticket-${simulationId}`,
    expires_at: '2026-09-07T01:00:00.000Z',
    signaling_url: `/api/v1/simulations/${simulationId}/voice/ws`,
    turn: { iceServers: [{ urls: 'stun:example.invalid' }] },
    media_session_id: `media-${simulationId}`,
  });
}

function requestBody(request: Request): Promise<unknown> {
  return request.clone().json().catch(() => null);
}

function enqueuePending(map: Record<string, DeferredResponse[]>, key: string) {
  return new Promise<Response>((resolve) => {
    map[key] = [...(map[key] ?? []), { resolve }];
  });
}

function resolveNextCreate(agentId: string) {
  const pending = pendingCreates[agentId]?.shift();
  assert(pending, `No pending create for ${agentId}`);
  pending.resolve(simulationResponse(agentId));
}

function resolveNextTurn(simulationId: string) {
  const pending = pendingTurns[simulationId]?.shift();
  assert(pending, `No pending turn for ${simulationId}`);
  pending.resolve(turnResponse(simulationId));
}

function resolveNextTicket(simulationId: string) {
  const pending = pendingTickets[simulationId]?.shift();
  assert(pending, `No pending ticket for ${simulationId}`);
  pending.resolve(ticketResponse(simulationId));
}

function rejectNextTurn(simulationId: string) {
  const pending = pendingTurns[simulationId]?.shift();
  assert(pending, `No pending turn for ${simulationId}`);
  pending.resolve(errorResponse(`turn failed for ${simulationId}`));
}

function rejectNextTicket(simulationId: string) {
  const pending = pendingTickets[simulationId]?.shift();
  assert(pending, `No pending ticket for ${simulationId}`);
  pending.resolve(errorResponse(`ticket failed for ${simulationId}`));
}

function installMocks() {
  if (mocksInstalled) return;
  mocksInstalled = true;
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: {
      getUserMedia: async () => {
        const track = new FakeMediaStreamTrack(`audio-${fakeTracks.length + 1}`);
        return new FakeMediaStream([track]) as unknown as MediaStream;
      },
    },
  });
  window.MediaStream = FakeMediaStream as unknown as typeof MediaStream;
  window.RTCPeerConnection = FakePeerConnection as unknown as typeof RTCPeerConnection;
  window.WebSocket = FakeWebSocket as unknown as typeof WebSocket;
  Object.defineProperty(window.HTMLMediaElement.prototype, 'srcObject', {
    configurable: true,
    get() {
      return (this as HTMLMediaElement & { __srcObject?: unknown }).__srcObject ?? null;
    },
    set(value: unknown) {
      (this as HTMLMediaElement & { __srcObject?: unknown }).__srcObject = value;
    },
  });
  window.addEventListener('unhandledrejection', (event) => {
    unhandledRejections.push(event.reason);
    event.preventDefault();
  });
}

function installFetchMock() {
  window.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (url.pathname === '/api/v1/auth/me') {
      return jsonResponse({
        user: {
          id: 'user-browser',
          email: 'operator@example.test',
          full_name: 'Browser Operator',
          is_active: true,
          default_establishment_id: establishmentId,
          created_at: '2026-09-07T00:00:00.000Z',
          updated_at: '2026-09-07T00:00:00.000Z',
        },
        memberships: [
          {
            establishment_id: establishmentId,
            establishment_name: 'Browser Establishment',
            role: 'admin',
          },
        ],
      });
    }

    const agentMatch = url.pathname.match(/^\/api\/v1\/agents\/([^/]+)$/);
    if (agentMatch && request.method === 'GET') {
      const agent = agents[agentMatch[1]];
      if (!agent) return jsonResponse({ detail: 'not found' }, { status: 404 });
      return jsonResponse(agent);
    }

    const createMatch = url.pathname.match(/^\/api\/v1\/agents\/([^/]+)\/simulations$/);
    if (createMatch && request.method === 'POST') {
      const agentId = createMatch[1];
      creationAgents.push(agentId);
      await requestBody(request);
      if (rejectNextCreateFor === agentId) {
        rejectNextCreateFor = null;
        return errorResponse(`create failed for ${agentId}`);
      }
      return enqueuePending(pendingCreates, agentId);
    }

    const getSimulationMatch = url.pathname.match(/^\/api\/v1\/agents\/([^/]+)\/simulations\/([^/]+)$/);
    if (getSimulationMatch && request.method === 'GET') {
      const agentId = getSimulationMatch[1];
      const simulationId = getSimulationMatch[2];
      if (failNextSimulationGetFor === simulationId) {
        failNextSimulationGetFor = null;
        return errorResponse(`recovery unavailable for ${simulationId}`);
      }
      return jsonResponse({
        simulation_id: simulationId,
        establishment_id: establishmentId,
        agent_id: agentId,
        agent_version_id: `version-${agentId}`,
        call_id: `call-${agentId}`,
        provider_mode: 'fake',
        status: 'active',
        created_at: '2026-09-07T00:00:00.000Z',
        operation_status: 'succeeded',
        execution_state: 'ready',
        can_submit: true,
      });
    }

    const turnMatch = url.pathname.match(/^\/api\/v1\/simulations\/([^/]+)\/turns$/);
    if (turnMatch && request.method === 'POST') {
      const simulationId = turnMatch[1];
      turnSimulationIds.push(simulationId);
      await requestBody(request);
      if (rejectNextTurnFor === simulationId) {
        rejectNextTurnFor = null;
        return errorResponse(`turn failed for ${simulationId}`);
      }
      return enqueuePending(pendingTurns, simulationId);
    }

    const turnRequestMatch = url.pathname.match(/^\/api\/v1\/simulations\/([^/]+)\/turn-requests\/([^/]+)$/);
    if (turnRequestMatch && request.method === 'GET') {
      pendingTurnRecoveryRequests += 1;
      return pendingTurnResponse(turnRequestMatch[1]);
    }

    const historyMatch = url.pathname.match(/^\/api\/v1\/agents\/([^/]+)\/simulations\/([^/]+)\/turns$/);
    if (historyMatch && request.method === 'GET') {
      return jsonResponse({
        items: [
          {
            turn_id: `history-pending-${historyMatch[2]}`,
            simulation_id: historyMatch[2],
            input_text: 'pending deadline body',
            response_text: null,
            tool_results: [],
            trace_id: `trace-history-${historyMatch[2]}`,
            created_at: '2026-09-07T00:00:00.000Z',
            operation_status: 'pending',
            execution_state: 'ready',
            can_submit: false,
          },
        ],
        next_cursor: null,
      });
    }

    const ticketMatch = url.pathname.match(/^\/api\/v1\/simulations\/([^/]+)\/voice-ticket$/);
    if (ticketMatch && request.method === 'POST') {
      const simulationId = ticketMatch[1];
      ticketSimulationIds.push(simulationId);
      if (rejectNextTicketFor === simulationId) {
        rejectNextTicketFor = null;
        return errorResponse(`ticket failed for ${simulationId}`);
      }
      return enqueuePending(pendingTickets, simulationId);
    }

    const message = `Unexpected request: ${request.method} ${url.pathname}`;
    unexpectedRequests.push(message);
    allUnexpectedRequests.push(message);
    console.error(message);
    return new Response(message, { status: 500 });
  };
}

function HarnessControls() {
  const navigate = useNavigate();

  useEffect(() => {
    navigateTo = navigate;
  }, [navigate]);

  return null;
}

function render() {
  if (!queryClient) {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
  }
  if (!root) {
    root = createRoot(document.getElementById('root') as HTMLElement);
  }
  root.render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[routePath]}>
        <AuthProvider>
          <HarnessControls />
          <Routes>
            <Route path="/agents/:id/test" element={<AgentTest />} />
            <Route path="/dashboard" element={<div>Dashboard</div>} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

function unmount() {
  root?.unmount();
  root = null;
  queryClient = null;
  navigateTo = null;
}

function resetHarness() {
  unmount();
  sessionStorage.clear();
  localStorage.setItem('access_token', 'browser-test-token');
  localStorage.setItem('current_establishment_id', establishmentId);
  routePath = '/agents/agent-a/test';
  creationAgents = [];
  turnSimulationIds = [];
  ticketSimulationIds = [];
  pendingCreates = {};
  pendingTurns = {};
  pendingTickets = {};
  pendingTurnRecoveryRequests = 0;
  rejectNextCreateFor = null;
  failNextSimulationGetFor = null;
  rejectNextTurnFor = null;
  rejectNextTicketFor = null;
  unexpectedRequests = [];
  unhandledRejections = [];
  fakeSockets = [];
  fakePeers = [];
  fakeTracks = [];
  streamId = 0;
}

async function writeRecoveryRecord(agentId: string, simulationId: string, turnKey: string) {
  const material = new TextEncoder().encode(`user-browser:${establishmentId}`);
  const digest = await crypto.subtle.digest('SHA-256', material);
  const scope = `opencall.simulationRecovery.${Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, '0')
  ).join('')}`;
  sessionStorage.setItem(scope, JSON.stringify({
    createKeys: { [agentId]: '00000000-0000-4000-8000-000000000001' },
    simulationIds: { [agentId]: simulationId },
    pendingTurnKeys: { [simulationId]: turnKey },
    retiredCreateKeys: {},
    retiredSimulationIds: {},
  }));
  return scope;
}

function text() {
  return document.body.innerText;
}

function buttonNamed(name: string): HTMLButtonElement {
  const button = Array.from(document.querySelectorAll('button')).find((candidate) =>
    candidate.textContent?.includes(name)
  );
  assert(button instanceof HTMLButtonElement, `${name} button was not rendered. Body: ${text()}`);
  return button;
}

function textarea(): HTMLTextAreaElement {
  const element = document.querySelector('textarea');
  assert(element instanceof HTMLTextAreaElement, `Textarea missing. Body: ${text()}`);
  return element;
}

function setTextareaValue(value: string) {
  const element = textarea();
  const valueSetter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
  assert(valueSetter, 'Textarea value setter missing');
  valueSetter.call(element, value);
  element.dispatchEvent(new Event('input', { bubbles: true }));
}

function click(element: HTMLElement) {
  element.dispatchEvent(new MouseEvent('click', { bubbles: true }));
}

async function waitForAgent(agentName: string) {
  await waitFor(() => assert(text().includes(agentName), `${agentName} was not rendered. Body: ${text()}`));
}

async function runRouteSwitchScenario() {
  resetHarness();
  render();
  await waitForAgent('Agent A');

  setTextareaValue('message for agent a');
  click(buttonNamed('Send text turn'));
  await waitFor(() => assert(creationAgents.includes('agent-a'), 'Agent A simulation create was not requested'));

  assert(navigateTo, 'Harness navigate is unavailable');
  navigateTo('/agents/agent-b/test');
  await waitForAgent('Agent B');
  resolveNextCreate('agent-a');
  await sleep(50);
  setTextareaValue('message kept for agent b');
  click(buttonNamed('Request browser voice ticket'));
  await waitFor(() => assert(creationAgents.includes('agent-b'), 'Agent B simulation create was not requested'));

  resolveNextCreate('agent-b');
  await waitFor(() => assert(ticketSimulationIds.includes('sim-agent-b'), 'Agent B voice ticket was not requested'));
  resolveNextTicket('sim-agent-b');
  await waitFor(() => assert(text().includes('media-sim-agent-b'), 'Agent B voice ticket was not rendered'));

  click(buttonNamed('Send text turn'));
  await waitFor(() => assert(turnSimulationIds.includes('sim-agent-b'), 'Agent B text turn was not requested'));
  resolveNextTurn('sim-agent-b');
  await waitFor(() => assert(text().includes('response for sim-agent-b'), 'Agent B turn response was not rendered'));
  await sleep(50);

  const snapshot = {
    creationAgents,
    turnSimulationIds,
    ticketSimulationIds,
    staleSimulationRendered: text().includes('sim-agent-a') || text().includes('call-agent-a'),
    staleAgentMessageRendered: text().includes('response for sim-agent-a'),
    retainedInput: textarea().value,
    unhandledRejections: unhandledRejections.length,
  };
  unmount();
  return snapshot;
}

async function runMediaCleanupScenario() {
  resetHarness();
  render();
  await waitForAgent('Agent A');
  click(buttonNamed('Request browser voice ticket'));
  await waitFor(() => assert(creationAgents.includes('agent-a'), 'Agent A simulation create was not requested'));
  resolveNextCreate('agent-a');
  await waitFor(() => assert(ticketSimulationIds.includes('sim-agent-a'), 'Agent A voice ticket was not requested'));
  resolveNextTicket('sim-agent-a');
  await waitFor(() => assert(text().includes('media-sim-agent-a'), 'Agent A voice ticket was not rendered'));
  click(buttonNamed('Start browser voice'));
  await waitFor(() => assert(fakeSockets.length === 1, 'Fake WebSocket was not created'));

  assert(navigateTo, 'Harness navigate is unavailable');
  navigateTo('/agents/agent-b/test');
  await waitForAgent('Agent B');
  await sleep(50);

  const snapshot = {
    socketsCreated: fakeSockets.length,
    firstSocketClosed: fakeSockets[0]?.closed ?? false,
    firstPeerClosed: fakePeers[0]?.closed ?? false,
    localTracksStopped: fakeTracks.length > 0 && fakeTracks.every((track) => track.stopped),
    renderedVoiceTicketCleared: !text().includes('media-sim-agent-a'),
    unhandledRejections: unhandledRejections.length,
  };
  unmount();
  return snapshot;
}

async function createAgentASimulation() {
  click(buttonNamed('Request browser voice ticket'));
  await waitFor(() => assert(creationAgents.includes('agent-a'), 'Agent A simulation create was not requested'));
  resolveNextCreate('agent-a');
  await waitFor(() => assert(ticketSimulationIds.includes('sim-agent-a'), 'Agent A voice ticket was not requested'));
  resolveNextTicket('sim-agent-a');
  await waitFor(() => assert(text().includes('media-sim-agent-a'), 'Agent A voice ticket was not rendered'));
}

async function runDelayedRouteResultsScenario() {
  resetHarness();
  render();
  await waitForAgent('Agent A');
  await createAgentASimulation();

  setTextareaValue('agent a delayed turn');
  click(buttonNamed('Send text turn'));
  await waitFor(() => assert(turnSimulationIds.includes('sim-agent-a'), 'Agent A delayed turn was not requested'));
  click(buttonNamed('Request browser voice ticket'));
  await waitFor(() => assert(ticketSimulationIds.filter((id) => id === 'sim-agent-a').length === 2, 'Agent A delayed ticket was not requested'));

  assert(navigateTo, 'Harness navigate is unavailable');
  navigateTo('/agents/agent-b/test');
  await waitForAgent('Agent B');
  setTextareaValue('new draft for agent b');
  rejectNextTurn('sim-agent-a');
  rejectNextTicket('sim-agent-a');
  await sleep(50);

  const sendButton = buttonNamed('Send text turn');
  const snapshot = {
    turnSimulationIds,
    ticketSimulationIds: ticketSimulationIds.slice(1),
    staleTurnRendered: text().includes('response for sim-agent-a'),
    staleTicketRendered: text().includes('media-sim-agent-a'),
    pendingClearedForAgentB: !sendButton.disabled,
    draftPreservedAfterStaleFailure: textarea().value,
    unhandledRejections: unhandledRejections.length,
  };
  unmount();
  return snapshot;
}

async function runUnmountResultsScenario() {
  resetHarness();
  render();
  await waitForAgent('Agent A');
  setTextareaValue('unmount before create resolves');
  click(buttonNamed('Send text turn'));
  await waitFor(() => assert(creationAgents.includes('agent-a'), 'Agent A create before unmount missing'));
  unmount();
  resolveNextCreate('agent-a');
  await sleep(50);
  return {
    creationAgents,
    turnSimulationIds,
    ticketSimulationIds,
    unhandledRejections: unhandledRejections.length,
  };
}

async function runRejectionScenarios() {
  resetHarness();
  render();
  await waitForAgent('Agent A');
  rejectNextCreateFor = 'agent-a';
  setTextareaValue('create should fail');
  click(buttonNamed('Send text turn'));
  await waitFor(() => assert(text().includes('Simulator request failed'), 'Create failure was not rendered'));
  const create = {
    visibleError: text().includes('Simulator request failed'),
    inputRetained: textarea().value,
    unhandledRejections: unhandledRejections.length,
  };
  unmount();

  resetHarness();
  render();
  await waitForAgent('Agent A');
  await createAgentASimulation();
  rejectNextTurnFor = 'sim-agent-a';
  setTextareaValue('turn should fail');
  click(buttonNamed('Send text turn'));
  await waitFor(() => assert(turnSimulationIds.includes('sim-agent-a'), 'Rejecting turn was not requested'));
  setTextareaValue('newer draft survives failed send');
  await waitFor(() => assert(text().includes('Simulator request failed'), 'Turn failure was not rendered'));
  const turn = {
    visibleError: text().includes('Simulator request failed'),
    inputPreservedAfterNewDraft: textarea().value,
    unhandledRejections: unhandledRejections.length,
  };
  unmount();

  resetHarness();
  render();
  await waitForAgent('Agent A');
  click(buttonNamed('Request browser voice ticket'));
  await waitFor(() => assert(creationAgents.includes('agent-a'), 'Agent A create for ticket rejection missing'));
  resolveNextCreate('agent-a');
  rejectNextTicketFor = 'sim-agent-a';
  await waitFor(() => assert(ticketSimulationIds.includes('sim-agent-a'), 'Rejecting ticket was not requested'));
  await waitFor(() => assert(text().includes('Simulator request failed'), 'Ticket failure was not rendered'));
  const ticket = {
    visibleError: text().includes('Simulator request failed'),
    unhandledRejections: unhandledRejections.length,
  };
  unmount();

  return { create, turn, ticket };
}

async function runConcurrentCreateScenario() {
  resetHarness();
  render();
  await waitForAgent('Agent A');
  setTextareaValue('coalesced text turn');
  click(buttonNamed('Send text turn'));
  click(buttonNamed('Request browser voice ticket'));
  await waitFor(() => assert(creationAgents.length === 1, 'Expected one coalesced simulation create'));
  resolveNextCreate('agent-a');
  await waitFor(() => assert(turnSimulationIds.includes('sim-agent-a'), 'Coalesced turn was not requested'));
  await waitFor(() => assert(ticketSimulationIds.includes('sim-agent-a'), 'Coalesced ticket was not requested'));
  resolveNextTurn('sim-agent-a');
  resolveNextTicket('sim-agent-a');
  await waitFor(() => assert(text().includes('response for sim-agent-a'), 'Coalesced turn response missing'));
  await waitFor(() => assert(text().includes('media-sim-agent-a'), 'Coalesced ticket response missing'));
  const snapshot = {
    creationAgents,
    turnSimulationIds,
    ticketSimulationIds,
    unhandledRejections: unhandledRejections.length,
  };
  unmount();
  return snapshot;
}

async function runPendingDeadlineScenario() {
  resetHarness();
  window.__SIMULATION_RECOVERY_POLL_INTERVAL_MS__ = 25;
  window.__SIMULATION_RECOVERY_MAX_WAIT_MS__ = 150;
  await writeRecoveryRecord('agent-a', 'sim-agent-a-pending', '00000000-0000-4000-8000-000000000002');
  const started = Date.now();
  render();
  await waitForAgent('Agent A');
  await waitFor(
    () => assert(
      text().includes('Simulation turn pending'),
      `Pending stop was not rendered after ${pendingTurnRecoveryRequests} recovery GETs. Body: ${text()}`
    ),
    2_000
  );
  setTextareaValue('blocked while pending');
  const snapshot = {
    elapsedMs: Date.now() - started,
    pendingTurnRecoveryRequests,
    visibleError: text().includes('Simulation turn pending'),
    textSubmitDisabled: buttonNamed('Send text turn').disabled,
    voiceSubmitDisabled: buttonNamed('Request browser voice ticket').disabled,
    unhandledRejections: unhandledRejections.length,
  };
  window.__SIMULATION_RECOVERY_POLL_INTERVAL_MS__ = undefined;
  window.__SIMULATION_RECOVERY_MAX_WAIT_MS__ = undefined;
  unmount();
  return snapshot;
}

async function runRecoveryServerErrorScenario() {
  resetHarness();
  const expectedSimulationId = 'sim-agent-a-transient';
  const expectedTurnKey = '00000000-0000-4000-8000-000000000003';
  const scope = await writeRecoveryRecord('agent-a', expectedSimulationId, expectedTurnKey);
  failNextSimulationGetFor = 'sim-agent-a-transient';
  render();
  await waitForAgent('Agent A');
  await waitFor(
    () => assert(
      text().includes('API Error: 503 Service Unavailable'),
      `Transient recovery error was not preserved. Body: ${text()}`
    ),
    2_000
  );
  setTextareaValue('blocked after transient recovery failure');
  const storedRecord = JSON.parse(sessionStorage.getItem(scope) ?? '{}');
  const snapshot = {
    visibleTransientError: text().includes('API Error: 503 Service Unavailable'),
    mislabeledNotFound: text().includes('Stored simulation request was not found'),
    noReplacementPost: creationAgents.length === 0,
    textSubmitDisabled: buttonNamed('Send text turn').disabled,
    voiceSubmitDisabled: buttonNamed('Request browser voice ticket').disabled,
    opaqueIdsPreserved: storedRecord.simulationIds?.['agent-a'] === expectedSimulationId
      && storedRecord.pendingTurnKeys?.[expectedSimulationId] === expectedTurnKey,
    unhandledRejections: unhandledRejections.length,
  };
  unmount();
  return snapshot;
}

window.runAgentTestLifecycleRegressionTest = async () => {
  installMocks();
  installFetchMock();
  allUnexpectedRequests = [];
  const routeSwitch = await runRouteSwitchScenario();
  const delayedRouteResults = await runDelayedRouteResultsScenario();
  const unmountResults = await runUnmountResultsScenario();
  const rejections = await runRejectionScenarios();
  const concurrentCreate = await runConcurrentCreateScenario();
  const pendingDeadline = await runPendingDeadlineScenario();
  const recoveryServerError = await runRecoveryServerErrorScenario();
  const mediaCleanup = await runMediaCleanupScenario();
  return {
    routeSwitch,
    delayedRouteResults,
    unmountResults,
    rejections,
    concurrentCreate,
    pendingDeadline,
    recoveryServerError,
    mediaCleanup,
    unexpectedRequests: allUnexpectedRequests,
  };
};
