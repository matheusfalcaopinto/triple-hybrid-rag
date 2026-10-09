import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { BrowserRouter } from 'react-router-dom';
import { useWebRTCSignaling } from '../src/api/hooks/useWebRTCSignaling';
import { AuthProvider, useAuth } from '../src/contexts/AuthContext';
import HandoffsQueue from '../src/pages/handoffs/HandoffsQueue';

type WebRTCTestSnapshot = {
  status: string;
  operatorState: string;
  operatorAudioActive: boolean;
  sentCommands: string[];
  ackedCommands: string[];
  lastAck: string | null;
  error: string | null;
};

type PendingMedia = {
  resolve: (stream: MediaStream) => void;
  reject: (error: Error) => void;
};

type FakeSocketRecord = {
  socket: FakeWebSocket;
  url: string;
};

type CapturedMutation = ReturnType<ReturnType<QueryClient['getMutationCache']>['getAll']>[number];

const snapshots: WebRTCTestSnapshot[] = [];
const PRODUCT_HANDOFF_ID = 'handoff-product-browser';
const ENGINE_HANDOFF_ID = 'realengine-browser';
const PRODUCT_SIGNALING_PATH = `/api/v1/calls/handoffs/${PRODUCT_HANDOFF_ID}/signaling`;
const RAW_ENGINE_SIGNALING_PATH = `/v2/handoffs/${ENGINE_HANDOFF_ID}/signaling`;
const unhandledRejections: string[] = [];
const pendingMedia: PendingMedia[] = [];
const mediaRequests: MediaStreamConstraints[] = [];
const fakeSockets: FakeSocketRecord[] = [];
const fakePeers: FakePeerConnection[] = [];
const fakeStreams: FakeMediaStream[] = [];
const pendingRemoteDescriptions: {
  reject: (error: Error) => void;
}[] = [];
const delayedMediaTicketResponses: {
  resolve: (response: Response) => void;
}[] = [];
const delayedOperatorSessionResponses: {
  resolve: (response: Response) => void;
}[] = [];
const delayedClaimResponses: {
  resolve: (response: Response) => void;
}[] = [];
const delayedHandoffQueueResponses: {
  resolve: (response: Response) => void;
}[] = [];
let handoffQueueStatus: 'queued' | 'claimed' | 'bridging' | 'declined' | 'cancelled' | 'failed' =
  'queued';
let handoffQueueMode: 'default' | 'delayed' | 'error' = 'default';
let handoffQueueOmitNext = false;
let handoffQueueRequests = 0;
let handoffClaimUpdatesQueue = true;
let handoffClaimPosts = 0;
let handoffDeclinePosts = 0;
let handoffCancelPosts = 0;
let operatorSessionMode: 'default' | 'delayed' = 'default';
let handoffClaimMode: 'default' | 'delayed' = 'default';
let handoffClaimTicket = 'ticket-browser';
let root: Root | null = null;
let queryClient: QueryClient | null = null;
let controls:
  | {
      start: (input: { wsUrl: string; turn?: Record<string, unknown> | null }) => Promise<void>;
      sendCommand: ReturnType<typeof useWebRTCSignaling>['sendCommand'];
      stop: () => void;
    }
  | null = null;
let failNextOffer = false;
let delayNextRemoteDescription = false;
let mediaMode: 'pending' | 'immediate' = 'immediate';
let handoffMediaTicketMode:
  | 'default'
  | 'retry'
  | 'unauthorized'
  | 'expired'
  | 'delayed'
  | 'mismatched' = 'default';
let handoffMediaTicketPosts = 0;
let streamId = 0;
let mocksInstalled = false;

class FakeMediaStreamTrack {
  readonly id: string;
  stopped = false;

  constructor(id: string) {
    this.id = id;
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
    fakeStreams.push(this);
  }

  getTracks() {
    return [...this.tracks];
  }

  addTrack(track: FakeMediaStreamTrack) {
    this.tracks.push(track);
  }
}

class FakePeerConnection {
  static readonly instances = fakePeers;

  readonly config: RTCConfiguration;
  readonly addedTracks: FakeMediaStreamTrack[] = [];
  readonly localDescriptions: RTCSessionDescriptionInit[] = [];
  readonly remoteDescriptions: RTCSessionDescriptionInit[] = [];
  readonly iceCandidates: RTCIceCandidateInit[] = [];
  ontrack: ((event: RTCTrackEvent) => void) | null = null;
  onicecandidate: ((event: RTCPeerConnectionIceEvent) => void) | null = null;
  onconnectionstatechange: ((event: Event) => void) | null = null;
  connectionState: RTCPeerConnectionState = 'new';
  signalingState: RTCSignalingState = 'have-local-offer';
  closed = false;

  constructor(config: RTCConfiguration = {}) {
    this.config = config;
    fakePeers.push(this);
  }

  addTrack(track: FakeMediaStreamTrack) {
    this.addedTracks.push(track);
    return { track } as unknown as RTCRtpSender;
  }

  async createOffer() {
    if (failNextOffer) {
      failNextOffer = false;
      throw new Error('offer failed');
    }
    return { type: 'offer' as RTCSdpType, sdp: 'fake-offer-sdp' };
  }

  async createAnswer() {
    return { type: 'answer' as RTCSdpType, sdp: 'fake-answer-sdp' };
  }

  async setLocalDescription(description: RTCSessionDescriptionInit) {
    this.localDescriptions.push(description);
  }

  async setRemoteDescription(description: RTCSessionDescriptionInit) {
    if (delayNextRemoteDescription) {
      delayNextRemoteDescription = false;
      return new Promise<void>((_resolve, reject) => {
        pendingRemoteDescriptions.push({
          reject,
        });
      });
    }
    this.remoteDescriptions.push(description);
    this.signalingState = 'stable';
  }

  async addIceCandidate(candidate: RTCIceCandidateInit) {
    this.iceCandidates.push(candidate);
  }

  close() {
    this.closed = true;
    this.connectionState = 'closed';
  }

  emitTrack(track: FakeMediaStreamTrack) {
    const stream = new FakeMediaStream([track]);
    this.ontrack?.({ streams: [stream] } as unknown as RTCTrackEvent);
  }

  setConnectionState(state: RTCPeerConnectionState) {
    this.connectionState = state;
    this.onconnectionstatechange?.(new Event('connectionstatechange'));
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
  sent: string[] = [];
  closed = false;
  failNextSend = false;

  constructor(url: string | URL) {
    this.url = String(url);
    fakeSockets.push({ socket: this, url: this.url });
  }

  send(data: string) {
    if (this.failNextSend) {
      this.failNextSend = false;
      throw new Error('socket send failed');
    }
    this.sent.push(data);
  }

  close() {
    if (this.readyState === FakeWebSocket.CLOSED) return;
    this.closed = true;
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.(new CloseEvent('close'));
  }

  open() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.(new Event('open'));
  }

  message(payload: unknown) {
    this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(payload) }));
  }

  fail() {
    this.onerror?.(new Event('error'));
  }
}

function createAudioStream() {
  const track = new FakeMediaStreamTrack(`audio-${streamId + 1}`);
  const stream = new FakeMediaStream([track]);
  return { stream: stream as unknown as MediaStream, track };
}

function installMocks() {
  if (mocksInstalled) return;
  mocksInstalled = true;
  window.addEventListener('unhandledrejection', (event) => {
    unhandledRejections.push(String(event.reason?.message ?? event.reason));
    event.preventDefault();
  });
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: {
      getUserMedia: async (constraints: MediaStreamConstraints) => {
        mediaRequests.push(constraints);
        const { stream } = createAudioStream();
        if (mediaMode === 'pending') {
          return new Promise<MediaStream>((resolve, reject) => {
            pendingMedia.push({ resolve, reject });
          });
        }
        return stream;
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
}

function Probe() {
  const signaling = useWebRTCSignaling();

  useEffect(() => {
    controls = {
      start: signaling.start,
      sendCommand: signaling.sendCommand,
      stop: signaling.stop,
    };
  }, [signaling.sendCommand, signaling.start, signaling.stop]);

  useEffect(() => {
    snapshots.push({
      status: signaling.status,
      operatorState: signaling.operatorState,
      operatorAudioActive: signaling.operatorAudioActive,
      sentCommands: signaling.sentCommands,
      ackedCommands: signaling.ackedCommands,
      lastAck: signaling.lastAck,
      error: signaling.error,
    });
  }, [
    signaling.ackedCommands,
    signaling.error,
    signaling.lastAck,
    signaling.operatorAudioActive,
    signaling.operatorState,
    signaling.sentCommands,
    signaling.status,
  ]);

  return <div data-status={signaling.status} />;
}

function HandoffAuthControls() {
  const { setCurrentEstablishment } = useAuth();

  return (
    <button
      type="button"
      onClick={() => {
        setCurrentEstablishment({
          establishment_id: 'est-browser-alt',
          establishment_name: 'Alternate Browser Establishment',
          role: 'admin',
        });
      }}
    >
      Switch tenant
    </button>
  );
}

function mount() {
  if (!root) {
    root = createRoot(document.getElementById('root') as HTMLElement);
  }
  root.render(<Probe />);
}

function unmount() {
  root?.unmount();
  root = null;
  queryClient = null;
  controls = null;
}

async function resetScenario() {
  unmount();
  snapshots.length = 0;
  pendingMedia.length = 0;
  pendingRemoteDescriptions.length = 0;
  mediaRequests.length = 0;
  fakeSockets.length = 0;
  fakePeers.length = 0;
  fakeStreams.length = 0;
  failNextOffer = false;
  delayNextRemoteDescription = false;
  mediaMode = 'immediate';
  mount();
  await waitFor(() => assert(controls, 'hook controls were not mounted'));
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

async function drainAsyncContinuation() {
  await Promise.resolve();
  await nextTick();
  await Promise.resolve();
}

function capturePendingMutation(): CapturedMutation {
  assert(queryClient, 'query client was not mounted');
  const pendingMutation = queryClient
    .getMutationCache()
    .getAll()
    .find((mutation) => mutation.state.status === 'pending');
  assert(pendingMutation, 'pending mutation was not captured');
  return pendingMutation;
}

async function waitForMutationSettled(mutation: CapturedMutation) {
  await waitFor(() => assert(mutation.state.status !== 'pending', 'captured mutation still pending'));
  await drainAsyncContinuation();
}

function currentStatus() {
  return snapshots[snapshots.length - 1]?.status ?? 'missing';
}

function currentError() {
  return snapshots[snapshots.length - 1]?.error ?? null;
}

function currentSnapshot() {
  const snapshot = snapshots[snapshots.length - 1];
  assert(snapshot, 'missing hook snapshot');
  return snapshot;
}

async function runLateMediaScenario() {
  await resetScenario();
  mediaMode = 'pending';
  const startPromise = controls?.start({ wsUrl: 'wss://example.test/late' });
  await waitFor(() => assertEqual(pendingMedia.length, 1, 'pending media request'));
  controls?.stop();
  const { stream, track } = createAudioStream();
  pendingMedia[0].resolve(stream);
  await startPromise;
  await nextTick();

  return {
    socketsCreated: fakeSockets.length,
    trackStopped: track.stopped,
    status: currentStatus(),
  };
}

async function startOpenedSession(url: string) {
  const startPromise = controls?.start({ wsUrl: url });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'socket created'));
  fakeSockets[0].socket.open();
  await startPromise;
  await nextTick();
}

async function startConnectedSession(url: string) {
  await controls?.start({ wsUrl: url });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'connected socket created'));
  fakeSockets[0].socket.open();
  await nextTick();
  fakePeers[0].setConnectionState('connected');
  await waitFor(() => assertEqual(currentStatus(), 'connected', 'peer connected status'));
}

function commandMessages(socket: FakeWebSocket) {
  return socket.sent
    .map((message) => JSON.parse(message) as { type?: string })
    .filter((message) =>
      ['intro_complete', 'mute', 'unmute', 'takeover', 'hangup'].includes(String(message.type))
    );
}

async function runCommandReadinessScenario() {
  await resetScenario();
  mediaMode = 'pending';
  const startPromise = controls?.start({ wsUrl: 'wss://example.test/readiness' });
  await waitFor(() => assertEqual(currentStatus(), 'requesting_media', 'requesting media status'));
  controls?.sendCommand('takeover');
  await nextTick();
  const duringMedia = currentSnapshot();

  const { stream } = createAudioStream();
  pendingMedia[0].resolve(stream);
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'connecting socket created'));
  controls?.sendCommand('mute');
  await nextTick();
  const duringConnecting = currentSnapshot();
  const sentDuringConnecting = commandMessages(fakeSockets[0].socket);
  fakeSockets[0].socket.open();
  await startPromise;
  await nextTick();
  controls?.sendCommand('hangup');
  await nextTick();
  const duringNegotiating = currentSnapshot();
  const sentDuringNegotiating = commandMessages(fakeSockets[0].socket);

  return {
    duringMedia,
    duringConnecting,
    sentDuringConnecting,
    duringNegotiating,
    sentDuringNegotiating,
  };
}

async function runConnectedCommandScenario() {
  await resetScenario();
  await startConnectedSession('wss://example.test/commands-connected');
  controls?.sendCommand('takeover');
  await waitFor(() =>
    assert(
      currentSnapshot().sentCommands.includes('takeover'),
      'takeover command was not recorded after connected send'
    )
  );
  const sentAfterTakeover = commandMessages(fakeSockets[0].socket);
  fakeSockets[0].socket.message({ ack: 'takeover', state: 'takeover_ready' });
  await waitFor(() =>
    assert(
      currentSnapshot().ackedCommands.includes('takeover'),
      'takeover ack was not recorded'
    )
  );
  controls?.sendCommand('unmute');
  await waitFor(() =>
    assert(
      currentSnapshot().sentCommands.includes('unmute'),
      'unmute command was not recorded after takeover ack'
    )
  );
  fakeSockets[0].socket.message({ ack: 'unmute', state: 'live' });
  await waitFor(() => assert(currentSnapshot().operatorAudioActive, 'operator audio not active'));

  return {
    sentCommands: currentSnapshot().sentCommands,
    ackedCommands: currentSnapshot().ackedCommands,
    operatorState: currentSnapshot().operatorState,
    operatorAudioActive: currentSnapshot().operatorAudioActive,
    commandMessages: commandMessages(fakeSockets[0].socket),
    sentAfterTakeover,
  };
}

async function runCommandSendFailureScenario() {
  await resetScenario();
  await startConnectedSession('wss://example.test/send-failure');
  fakeSockets[0].socket.failNextSend = true;
  controls?.sendCommand('mute');
  await nextTick();
  await nextTick();

  return {
    sentCommands: currentSnapshot().sentCommands,
    operatorState: currentSnapshot().operatorState,
    status: currentSnapshot().status,
    error: currentSnapshot().error,
    commandMessages: commandMessages(fakeSockets[0].socket),
  };
}

async function runUnmuteAckDependencyScenario() {
  await resetScenario();
  await startConnectedSession('wss://example.test/unmute-dependency');
  controls?.sendCommand('unmute');
  await nextTick();
  const beforeTakeover = currentSnapshot();
  const messagesBeforeTakeover = commandMessages(fakeSockets[0].socket);
  fakeSockets[0].socket.message({ ack: 'unmute', state: 'live' });
  await nextTick();
  const afterEarlyUnmuteAck = currentSnapshot();
  controls?.sendCommand('takeover');
  await waitFor(() =>
    assert(
      currentSnapshot().sentCommands.includes('takeover'),
      'takeover command was not recorded'
    )
  );
  controls?.sendCommand('unmute');
  await nextTick();
  const afterUnackedTakeoverAttempt = currentSnapshot();
  const messagesBeforeTakeoverAck = commandMessages(fakeSockets[0].socket);
  fakeSockets[0].socket.message({ ack: 'takeover', state: 'takeover_ready' });
  await waitFor(() =>
    assert(
      currentSnapshot().ackedCommands.includes('takeover'),
      'takeover ack was not recorded'
    )
  );
  controls?.sendCommand('unmute');
  await waitFor(() =>
    assert(
      currentSnapshot().sentCommands.includes('unmute'),
      'unmute was not recorded after takeover ack'
    )
  );

  return {
    beforeTakeover,
    messagesBeforeTakeover,
    afterEarlyUnmuteAck,
    afterUnackedTakeoverAttempt,
    messagesBeforeTakeoverAck,
    afterTakeoverAck: currentSnapshot(),
    commandMessages: commandMessages(fakeSockets[0].socket),
  };
}

async function runStaleSocketScenario() {
  await resetScenario();
  await startOpenedSession('wss://example.test/old');
  const oldSocket = fakeSockets[0].socket;
  const oldClose = oldSocket.onclose;
  const oldError = oldSocket.onerror;
  await controls?.start({ wsUrl: 'wss://example.test/new' });
  await waitFor(() => assertEqual(fakeSockets.length, 2, 'replacement socket created'));
  oldClose?.(new CloseEvent('close'));
  await nextTick();
  const statusAfterOldClose = currentStatus();
  oldError?.(new Event('error'));
  await nextTick();

  return {
    statusAfterOldClose,
    statusAfterOldError: currentStatus(),
  };
}

async function runInFlightSignalScenario() {
  await resetScenario();
  await startOpenedSession('wss://example.test/in-flight-old');
  delayNextRemoteDescription = true;
  fakeSockets[0].socket.message({ type: 'answer', sdp: 'stale-answer' });
  await waitFor(() =>
    assertEqual(pendingRemoteDescriptions.length, 1, 'pending remote description')
  );
  await controls?.start({ wsUrl: 'wss://example.test/in-flight-new' });
  await waitFor(() => assertEqual(fakeSockets.length, 2, 'replacement socket after signal'));
  const replacementSocket = fakeSockets[1].socket;
  pendingRemoteDescriptions[0].reject(new Error('stale signal failed'));
  await nextTick();
  await nextTick();

  return {
    statusAfterStaleFailure: currentStatus(),
    replacementSocketClosed: replacementSocket.closed,
  };
}

async function runEngineErrorScenario() {
  await resetScenario();
  await controls?.start({ wsUrl: 'wss://example.test/engine-error' });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'engine error socket created'));
  const track = fakePeers[0].addedTracks[0];
  const peer = fakePeers[0];
  const socket = fakeSockets[0].socket;
  socket.message({
    type: 'error',
    error: 'webrtc_unavailable',
    detail: 'internal GPU OOM token=super-secret',
  });
  await waitFor(() => assertEqual(currentStatus(), 'error', 'engine error status'));

  return {
    status: currentStatus(),
    error: currentError(),
    rawDetailLeaked: String(currentError()).includes('super-secret'),
    trackStopped: track.stopped,
    socketClosed: socket.closed,
    peerClosed: peer.closed,
  };
}

async function runStaleEngineErrorScenario() {
  await resetScenario();
  await startOpenedSession('wss://example.test/stale-engine-error-old');
  const oldMessage = fakeSockets[0].socket.onmessage;
  await controls?.start({ wsUrl: 'wss://example.test/stale-engine-error-new' });
  await waitFor(() => assertEqual(fakeSockets.length, 2, 'replacement socket after stale error'));
  const replacementSocket = fakeSockets[1].socket;
  oldMessage?.(new MessageEvent('message', {
    data: JSON.stringify({
      type: 'error',
      error: 'webrtc_unavailable',
      detail: 'stale failure',
    }),
  }));
  await nextTick();

  return {
    statusAfterStaleError: currentStatus(),
    replacementSocketClosed: replacementSocket.closed,
  };
}

async function runStaleTrackScenario() {
  await resetScenario();
  await startOpenedSession('wss://example.test/stale-track-old');
  const oldTrack = fakePeers[0].ontrack;
  await controls?.start({ wsUrl: 'wss://example.test/stale-track-new' });
  await waitFor(() => assertEqual(fakeSockets.length, 2, 'replacement socket after stale track'));
  const replacementRemoteStream = fakeStreams[3];
  const staleRemoteTrack = new FakeMediaStreamTrack('stale-remote-audio');
  const eventStream = new FakeMediaStream([staleRemoteTrack]);
  oldTrack?.({ streams: [eventStream] } as unknown as RTCTrackEvent);
  await nextTick();

  return {
    replacementRemoteTrackCount: replacementRemoteStream.getTracks().length,
  };
}

async function runSocketCleanupScenario() {
  await resetScenario();
  await controls?.start({ wsUrl: 'wss://example.test/error' });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'error socket created'));
  const errorTrack = fakePeers[0].addedTracks[0];
  fakeSockets[0].socket.fail();
  await waitFor(() => assert(errorTrack.stopped, 'track was not stopped after socket error'));

  await resetScenario();
  await controls?.start({ wsUrl: 'wss://example.test/close' });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'close socket created'));
  const closeTrack = fakePeers[0].addedTracks[0];
  fakeSockets[0].socket.onclose?.(new CloseEvent('close'));
  await waitFor(() => assert(closeTrack.stopped, 'track was not stopped after socket close'));

  return {
    errorTrackStopped: errorTrack.stopped,
    closeTrackStopped: closeTrack.stopped,
  };
}

async function runOpenFailureScenario() {
  await resetScenario();
  failNextOffer = true;
  await controls?.start({ wsUrl: 'wss://example.test/open-failure' });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'open failure socket created'));
  const track = fakePeers[0].addedTracks[0];
  fakeSockets[0].socket.open();
  await waitFor(() => assertEqual(currentStatus(), 'error', 'open failure status'));

  return {
    status: currentStatus(),
    trackStopped: track.stopped,
  };
}

async function runConnectionGateScenario() {
  await resetScenario();
  await controls?.start({ wsUrl: 'wss://example.test/connection' });
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'connection socket created'));
  fakeSockets[0].socket.open();
  await nextTick();
  fakeSockets[0].socket.message({ type: 'answer', sdp: 'fake-answer' });
  await nextTick();
  const statusAfterAnswer = currentStatus();
  fakePeers[0].emitTrack(new FakeMediaStreamTrack('remote-audio'));
  await nextTick();
  const statusAfterTrack = currentStatus();
  fakePeers[0].setConnectionState('connected');
  await waitFor(() => assertEqual(currentStatus(), 'connected', 'peer connected status'));

  return {
    statusAfterAnswer,
    statusAfterTrack,
    statusAfterPeerConnected: currentStatus(),
  };
}

function makeJsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
}

function installHandoffFetchMock() {
  localStorage.setItem('access_token', 'browser-test-token');
  localStorage.setItem('current_establishment_id', 'est-browser');
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), window.location.origin);
    const method = init?.method ?? 'GET';

    if (url.pathname.endsWith('/api/v1/auth/me')) {
      return makeJsonResponse({
        user: {
          id: 'user-browser',
          email: 'operator@example.test',
          full_name: 'Browser Operator',
          is_active: true,
          default_establishment_id: 'est-browser',
          created_at: '2026-09-07T00:00:00Z',
          updated_at: '2026-09-07T00:00:00Z',
        },
        memberships: [
          {
            establishment_id: 'est-browser',
            establishment_name: 'Browser Establishment',
            role: 'admin',
          },
          {
            establishment_id: 'est-browser-alt',
            establishment_name: 'Alternate Browser Establishment',
            role: 'admin',
          },
        ],
      });
    }

    if (url.pathname.endsWith('/api/v1/calls/handoffs/queue')) {
      handoffQueueRequests += 1;
      if (handoffQueueMode === 'delayed') {
        return new Promise<Response>((resolve) => {
          delayedHandoffQueueResponses.push({ resolve });
        });
      }
      if (handoffQueueMode === 'error') {
        return makeJsonResponse({ detail: 'queue unavailable' }, { status: 503 });
      }
      if (
        handoffQueueOmitNext ||
        ['declined', 'cancelled', 'failed'].includes(handoffQueueStatus)
      ) {
        handoffQueueOmitNext = false;
        return handoffQueueResponse([]);
      }
      return handoffQueueResponse([handoffQueueItem(handoffQueueStatus)]);
    }

    if (method === 'POST' && url.pathname.endsWith('/api/v1/calls/handoffs/operator-session')) {
      if (operatorSessionMode === 'delayed') {
        return new Promise<Response>((resolve) => {
          delayedOperatorSessionResponses.push({ resolve });
        });
      }
      return operatorSessionResponse();
    }

    if (method === 'POST' && url.pathname.endsWith(`/api/v1/calls/handoffs/${PRODUCT_HANDOFF_ID}/claim`)) {
      handoffClaimPosts += 1;
      if (handoffClaimUpdatesQueue) {
        handoffQueueStatus = 'claimed';
      }
      if (handoffClaimMode === 'delayed') {
        return new Promise<Response>((resolve) => {
          delayedClaimResponses.push({ resolve });
        });
      }
      return claimResponse(handoffClaimTicket);
    }

    if (method === 'POST' && url.pathname.endsWith(`/api/v1/calls/handoffs/${PRODUCT_HANDOFF_ID}/media-ticket`)) {
      handoffMediaTicketPosts += 1;
      if (handoffMediaTicketMode === 'unauthorized') {
        return makeJsonResponse({ detail: 'ticket expired' }, { status: 403, statusText: 'Forbidden' });
      }
      if (handoffMediaTicketMode === 'expired') {
        return makeJsonResponse(
          { detail: { code: 'handoff_expired', message: 'Handoff media session expired' } },
          { status: 409, statusText: 'Conflict' }
        );
      }
      if (handoffMediaTicketMode === 'delayed') {
        return new Promise<Response>((resolve) => {
          delayedMediaTicketResponses.push({ resolve });
        });
      }
      if (handoffMediaTicketMode === 'mismatched') {
        return mediaTicketResponse('ticket-other-handoff', 'handoff-other-browser');
      }
      const ticket =
        handoffMediaTicketMode === 'retry'
          ? `ticket-renew-${handoffMediaTicketPosts}`
          : 'ticket-browser';
      return mediaTicketResponse(ticket);
    }

    if (method === 'POST' && url.pathname.endsWith(`/api/v1/calls/handoffs/${PRODUCT_HANDOFF_ID}/decline`)) {
      handoffDeclinePosts += 1;
      handoffQueueStatus = 'declined';
      return terminalHandoffResponse('declined');
    }

    if (method === 'POST' && url.pathname.endsWith(`/api/v1/calls/handoffs/${PRODUCT_HANDOFF_ID}/cancel`)) {
      handoffCancelPosts += 1;
      handoffQueueStatus = 'cancelled';
      return terminalHandoffResponse('cancelled');
    }

    return makeJsonResponse({ error: 'unexpected request', path: url.pathname }, { status: 404 });
  };
}

function buttonNamed(name: string): HTMLButtonElement {
  const button = Array.from(document.querySelectorAll('button')).find((candidate) =>
    candidate.textContent?.includes(name)
  );
  assert(button instanceof HTMLButtonElement, `${name} button was not rendered`);
  return button;
}

function operatorSessionResponse() {
  return makeJsonResponse({
    operator_session_id: 'operator-browser',
    establishment_id: 'est-browser',
    user_id: 'user-browser',
    status: 'available',
    display_name: 'Browser Operator',
    last_seen_at: '2026-09-07T00:00:00Z',
  });
}

function handoffQueueItem(status = handoffQueueStatus) {
  return {
    handoff_id: PRODUCT_HANDOFF_ID,
    call_id: 'call-browser',
    establishment_id: 'est-browser',
    status,
    mode: 'warm_browser',
    fallback_mode: 'browser',
    reason: 'Rendered readiness regression',
    media_session_id: 'media-browser',
    signaling_url: PRODUCT_SIGNALING_PATH,
    created_at: '2026-09-07T00:00:00Z',
    expires_at: '2026-09-07T00:05:00Z',
    trace_id: 'trace-browser',
  };
}

function handoffQueueResponse(items: ReturnType<typeof handoffQueueItem>[]) {
  return makeJsonResponse({ items });
}

function claimResponse(ticket: string, handoffId = PRODUCT_HANDOFF_ID) {
  return makeJsonResponse({
    call_id: 'call-browser',
    handoff_id: handoffId,
    status: 'claimed',
    mode: 'warm_browser',
    fallback_mode: 'browser',
    media_session_id: 'media-browser',
    media_ticket: ticket,
    media_ticket_expires_at: '2026-09-07T00:05:00Z',
    turn: null,
    signaling_url: PRODUCT_SIGNALING_PATH,
    engine_signaling_url: RAW_ENGINE_SIGNALING_PATH,
    expires_at: '2026-09-07T00:05:00Z',
    trace_id: 'trace-browser',
  });
}

function mediaTicketResponse(ticket: string, handoffId = PRODUCT_HANDOFF_ID) {
  return claimResponse(ticket, handoffId);
}

function terminalHandoffResponse(status: 'declined' | 'cancelled' | 'failed') {
  return makeJsonResponse({
    handoff_id: PRODUCT_HANDOFF_ID,
    call_id: 'call-browser',
    establishment_id: 'est-browser',
    status,
    mode: 'warm_browser',
    fallback_mode: 'browser',
    reason: status,
    media_session_id: 'media-browser',
    signaling_url: PRODUCT_SIGNALING_PATH,
    created_at: '2026-09-07T00:00:00Z',
    expires_at: '2026-09-07T00:05:00Z',
    claimed_at: status === 'cancelled' ? '2026-09-07T00:01:00Z' : null,
    trace_id: 'trace-browser',
  });
}

async function renderHandoffsQueue() {
  unmount();
  snapshots.length = 0;
  pendingMedia.length = 0;
  pendingRemoteDescriptions.length = 0;
  mediaRequests.length = 0;
  fakeSockets.length = 0;
  fakePeers.length = 0;
  fakeStreams.length = 0;
  delayedMediaTicketResponses.length = 0;
  delayedOperatorSessionResponses.length = 0;
  delayedClaimResponses.length = 0;
  delayedHandoffQueueResponses.length = 0;
  failNextOffer = false;
  delayNextRemoteDescription = false;
  mediaMode = 'immediate';
  handoffMediaTicketMode = 'default';
  handoffMediaTicketPosts = 0;
  handoffQueueStatus = 'queued';
  handoffQueueMode = 'default';
  handoffQueueOmitNext = false;
  handoffQueueRequests = 0;
  handoffClaimUpdatesQueue = true;
  handoffClaimPosts = 0;
  handoffDeclinePosts = 0;
  handoffCancelPosts = 0;
  operatorSessionMode = 'default';
  handoffClaimMode = 'default';
  handoffClaimTicket = 'ticket-browser';
  installHandoffFetchMock();
  queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  root = createRoot(document.getElementById('root') as HTMLElement);
  root.render(
    <BrowserRouter>
      <QueryClientProvider client={queryClient}>
        <AuthProvider>
          <HandoffAuthControls />
          <HandoffsQueue />
        </AuthProvider>
      </QueryClientProvider>
    </BrowserRouter>
  );
  await waitFor(() => assert(buttonNamed('Claim'), 'handoff claim button rendered'));
}

async function claimRenderedHandoff() {
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
}

async function connectClaimedHandoff() {
  await claimRenderedHandoff();
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'handoff socket was not created'));
  fakeSockets[0].socket.open();
  await nextTick();
  fakePeers[0].setConnectionState('connected');
  await waitFor(() => assert(buttonNamed('WebRTC active').disabled, 'handoff did not connect'));
}

function claimedMediaRendered() {
  return document.body.innerText.includes('Claimed handoff media');
}

async function refetchHandoffQueue() {
  assert(queryClient, 'query client was not mounted');
  await queryClient.refetchQueries({ queryKey: ['calls', 'handoffs', 'est-browser'] });
  await nextTick();
}

async function cancelHandoffQueueQueries() {
  assert(queryClient, 'query client was not mounted');
  await queryClient.cancelQueries({ queryKey: ['calls', 'handoffs', 'est-browser'] });
}

function resolveDelayedHandoffQueues(response: Response) {
  const pending = delayedHandoffQueueResponses.splice(0);
  pending.forEach((entry) => entry.resolve(response.clone()));
}

function commandButtonStates() {
  return {
    introComplete: buttonNamed('Intro complete').disabled,
    takeover: buttonNamed('Takeover').disabled,
    unmute: buttonNamed('Unmute mic').disabled,
    mute: buttonNamed('Mute mic').disabled,
    hangup: buttonNamed('Hangup bridge').disabled,
  };
}

async function runHandoffsQueueReadinessRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
  const beforeStart = commandButtonStates();
  const startButton = buttonNamed('Start WebRTC');
  assert(!startButton.disabled, `start WebRTC button disabled; page text: ${document.body.innerText}`);
  startButton.click();
  await waitFor(() => {
    assertEqual(
      fakeSockets.length,
      1,
      `handoff socket created; page text: ${document.body.innerText}`
    );
  });
  const openedSocketUrl = fakeSockets[0].url;
  const renderedSignalingText = document.body.innerText;
  const whileConnecting = commandButtonStates();
  fakeSockets[0].socket.open();
  await nextTick();
  const whileNegotiating = commandButtonStates();
  fakePeers[0].setConnectionState('connected');
  await waitFor(() => assert(!buttonNamed('Takeover').disabled, 'takeover remained disabled'));
  const afterConnected = commandButtonStates();
  buttonNamed('Takeover').click();
  await waitFor(() =>
    assert(
      commandMessages(fakeSockets[0].socket).some((message) => message.type === 'takeover'),
      'page takeover click was not sent'
    )
  );
  const afterTakeoverSent = commandButtonStates();
  fakeSockets[0].socket.message({ ack: 'takeover', state: 'takeover_ready' });
  await waitFor(() => assert(!buttonNamed('Unmute mic').disabled, 'unmute remained disabled'));
  const afterTakeoverAck = commandButtonStates();
  unmount();

  return {
    beforeStart,
    openedSocketUrl,
    renderedSignalingText,
    rawEngineSignalingPath: RAW_ENGINE_SIGNALING_PATH,
    productSignalingPath: PRODUCT_SIGNALING_PATH,
    whileConnecting,
    whileNegotiating,
    afterConnected,
    afterTakeoverSent,
    afterTakeoverAck,
  };
}

async function runHandoffTicketRenewalRetryRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
  handoffMediaTicketMode = 'retry';
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 1, 'first renewal was not requested'));
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'first renewed socket was not created'));
  const firstSocketUrl = fakeSockets[0].url;
  fakeSockets[0].socket.fail();
  await waitFor(() =>
    assert(
      document.body.innerText.includes('Browser media failed: Signaling WebSocket failed'),
      `first socket failure was not visible. Body: ${document.body.innerText}`
    )
  );
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 2, 'retry renewal was not requested'));
  await waitFor(() => assertEqual(fakeSockets.length, 2, 'retry renewed socket was not created'));
  const retrySocketUrl = fakeSockets[1].url;
  fakeSockets[1].socket.open();
  await nextTick();
  fakePeers[1].setConnectionState('connected');
  await waitFor(() => assert(buttonNamed('WebRTC active').disabled, 'active connection state missing'));
  const activeButtonDisabled = buttonNamed('WebRTC active').disabled;
  unmount();

  return {
    firstSocketUrl,
    retrySocketUrl,
    handoffMediaTicketPosts,
    activeButtonDisabled,
    socketCount: fakeSockets.length,
  };
}

async function runHandoffTicketRenewalStaleRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));

  handoffMediaTicketMode = 'delayed';
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 1, 'delayed renewal was not requested'));
  buttonNamed('End session').click();
  delayedMediaTicketResponses[0].resolve(mediaTicketResponse('ticket-late-ended'));
  await nextTick();
  await waitFor(() => assertEqual(fakeSockets.length, 0, 'ended delayed renewal opened a socket'));
  await waitFor(() => assert(!buttonNamed('Start WebRTC').disabled, 'start button stayed disabled after ended delayed renewal'));

  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 2, 'second delayed renewal was not requested'));
  buttonNamed('Claim').click();
  await waitFor(() => assertEqual(delayedMediaTicketResponses.length, 2, 'second delayed renewal was not pending'));
  delayedMediaTicketResponses[1].resolve(mediaTicketResponse('ticket-late-claim-switch'));
  await nextTick();
  await waitFor(() => assertEqual(fakeSockets.length, 0, 'claim switch delayed renewal opened a socket'));

  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 3, 'third delayed renewal was not requested'));
  window.dispatchEvent(new Event('auth:logout'));
  delayedMediaTicketResponses[2].resolve(mediaTicketResponse('ticket-late-tenant-cleared'));
  await nextTick();
  await waitFor(() => assertEqual(fakeSockets.length, 0, 'tenant-cleared delayed renewal opened a socket'));
  const tenantClearedSocketCount = fakeSockets.length;

  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered after tenant test reset'));
  handoffMediaTicketMode = 'delayed';
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 1, 'unmount delayed renewal was not requested'));
  unmount();
  delayedMediaTicketResponses[0].resolve(mediaTicketResponse('ticket-late-unmount'));
  await nextTick();

  return {
    tenantClearedSocketCount,
    unmountRenewalPosts: handoffMediaTicketPosts,
    socketCountAfterEndClaimSwitchAndUnmount: fakeSockets.length,
  };
}

async function runHandoffTicketRenewalDoubleClickRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
  handoffMediaTicketMode = 'delayed';
  const startButton = buttonNamed('Start WebRTC');
  startButton.click();
  startButton.click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 1, 'double click requested duplicate renewals'));
  assertEqual(delayedMediaTicketResponses.length, 1, 'double click created duplicate pending renewals');
  delayedMediaTicketResponses[0].resolve(mediaTicketResponse('ticket-single-click'));
  await waitFor(() => assertEqual(fakeSockets.length, 1, 'single renewed socket was not created'));
  unmount();

  return {
    handoffMediaTicketPosts,
    pendingRenewals: delayedMediaTicketResponses.length,
    socketCount: fakeSockets.length,
  };
}

async function runHandoffTicketRenewalFailureRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
  handoffMediaTicketMode = 'unauthorized';
  buttonNamed('Start WebRTC').click();
  await waitFor(() =>
    assert(
      document.body.innerText.includes('Media ticket renewal failed: API Error: 403 Forbidden'),
      `renewal failure was not visible. Body: ${document.body.innerText}`
    )
  );
  const visibleError = document.body.innerText.includes(
    'Media ticket renewal failed: API Error: 403 Forbidden'
  );
  unmount();

  return {
    handoffMediaTicketPosts,
    visibleError,
    socketCount: fakeSockets.length,
  };
}

async function runHandoffTicketExpiredRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
  const renderedBeforeStart = document.body.innerText;
  handoffMediaTicketMode = 'expired';
  buttonNamed('Start WebRTC').click();
  await waitFor(() =>
    assert(
      document.body.innerText.includes(
        'Media ticket renewal failed: API Error: 409 Conflict: Handoff media session expired'
      ),
      `expired renewal failure was not visible. Body: ${document.body.innerText}`
    )
  );
  const renderedAfterStart = document.body.innerText;
  const visibleError = renderedAfterStart.includes(
    'Media ticket renewal failed: API Error: 409 Conflict: Handoff media session expired'
  );
  unmount();

  return {
    handoffMediaTicketPosts,
    visibleError,
    socketCount: fakeSockets.length,
    preRenewalTicketRendered: renderedBeforeStart.includes('ticket=ticket-browser'),
    staleTicketReused: fakeSockets.some((entry) => entry.url.includes('ticket=ticket-browser')),
  };
}

async function runHandoffTicketMismatchedRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  buttonNamed('Claim').click();
  await waitFor(() => assert(buttonNamed('Start WebRTC'), 'start WebRTC button rendered'));
  handoffMediaTicketMode = 'mismatched';
  buttonNamed('Start WebRTC').click();
  await waitFor(() =>
    assert(
      document.body.innerText.includes(
        'Media ticket renewal failed: Media ticket renewal returned a different handoff.'
      ),
      `mismatched renewal failure was not visible. Body: ${document.body.innerText}`
    )
  );
  const visibleError = document.body.innerText.includes(
    'Media ticket renewal failed: Media ticket renewal returned a different handoff.'
  );
  unmount();

  return {
    handoffMediaTicketPosts,
    visibleError,
    socketCount: fakeSockets.length,
  };
}

async function runHandoffLocalTerminalLifecycleRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  await connectClaimedHandoff();
  buttonNamed('Cancel').click();
  await waitFor(() => assert(!claimedMediaRendered(), 'cancel left claimed media panel rendered'));
  const cancelSocketClosed = fakeSockets[0].socket.closed;
  const cancelPeerClosed = fakePeers[0].closed;
  const cancelPosts = handoffCancelPosts;

  await renderHandoffsQueue();
  await connectClaimedHandoff();
  buttonNamed('Decline').click();
  await waitFor(() => assert(!claimedMediaRendered(), 'decline left claimed media panel rendered'));
  const declineSocketClosed = fakeSockets[0].socket.closed;
  const declinePeerClosed = fakePeers[0].closed;
  const declinePosts = handoffDeclinePosts;
  unmount();

  return {
    handoffCancelPosts: cancelPosts,
    handoffDeclinePosts: declinePosts,
    cancelSocketClosed,
    cancelPeerClosed,
    declineSocketClosed,
    declinePeerClosed,
  };
}

async function runHandoffPendingTerminalInvalidationRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  await claimRenderedHandoff();
  handoffMediaTicketMode = 'delayed';
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 1, 'delayed renewal was not requested'));
  buttonNamed('Cancel').click();
  await waitFor(() => assert(!claimedMediaRendered(), 'pending cancel left claimed media panel rendered'));
  delayedMediaTicketResponses[0].resolve(mediaTicketResponse('ticket-after-cancel'));
  await nextTick();
  await waitFor(() => assertEqual(fakeSockets.length, 0, 'cancelled delayed renewal opened a socket'));
  const visibleRenewalError = document.body.innerText.includes('Media ticket renewal failed:');
  unmount();

  return {
    handoffCancelPosts,
    handoffMediaTicketPosts,
    socketCount: fakeSockets.length,
    visibleRenewalError,
  };
}

async function runHandoffDelayedClaimLifecycleRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  operatorSessionMode = 'delayed';
  buttonNamed('Claim').click();
  await waitFor(() =>
    assertEqual(delayedOperatorSessionResponses.length, 1, 'operator session was not delayed')
  );
  window.dispatchEvent(new Event('auth:logout'));
  delayedOperatorSessionResponses[0].resolve(operatorSessionResponse());
  await nextTick();
  await waitFor(() => assert(!claimedMediaRendered(), 'logged-out operator response claimed handoff'));
  const operatorSessionAfterLogout = document.body.innerText.includes('operator-browser');

  await renderHandoffsQueue();
  operatorSessionMode = 'delayed';
  buttonNamed('Claim').click();
  await waitFor(() =>
    assertEqual(delayedOperatorSessionResponses.length, 1, 'unmount operator session was not delayed')
  );
  const unmountOperatorMutation = capturePendingMutation();
  unmount();
  delayedOperatorSessionResponses[0].resolve(operatorSessionResponse());
  await waitForMutationSettled(unmountOperatorMutation);
  const operatorUnmountSocketCount = fakeSockets.length;
  const operatorUnmountClaimPosts = handoffClaimPosts;

  await renderHandoffsQueue();
  buttonNamed('Available').click();
  await waitFor(() =>
    assert(document.body.innerText.includes('operator-browser'), 'operator session was not rendered')
  );
  handoffClaimMode = 'delayed';
  buttonNamed('Claim').click();
  await waitFor(() => assertEqual(delayedClaimResponses.length, 1, 'claim was not delayed'));
  window.dispatchEvent(new Event('auth:logout'));
  delayedClaimResponses[0].resolve(claimResponse('ticket-stale-tenant-claim'));
  await nextTick();
  await waitFor(() => assert(!claimedMediaRendered(), 'logged-out claim response rendered panel'));

  await renderHandoffsQueue();
  buttonNamed('Available').click();
  await waitFor(() =>
    assert(document.body.innerText.includes('operator-browser'), 'operator session was not rerendered')
  );
  handoffClaimMode = 'delayed';
  buttonNamed('Claim').click();
  await waitFor(() => assertEqual(delayedClaimResponses.length, 1, 'unmount claim was not delayed'));
  const unmountClaimMutation = capturePendingMutation();
  const queueRequestsBeforeClaimUnmount = handoffQueueRequests;
  unmount();
  delayedClaimResponses[0].resolve(claimResponse('ticket-stale-unmount-claim'));
  await waitForMutationSettled(unmountClaimMutation);
  const queueRequestsAfterClaimUnmount = handoffQueueRequests;

  return {
    operatorSessionAfterLogout,
    operatorUnmountSocketCount,
    operatorUnmountClaimPosts,
    queueRequestsBeforeClaimUnmount,
    queueRequestsAfterClaimUnmount,
    socketCount: fakeSockets.length,
  };
}

async function runHandoffRemoteTerminalLifecycleRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  handoffClaimUpdatesQueue = false;
  await claimRenderedHandoff();
  await cancelHandoffQueueQueries();

  handoffQueueOmitNext = true;
  await refetchHandoffQueue();
  const survivedStaleAbsence = claimedMediaRendered();

  handoffQueueStatus = 'bridging';
  await refetchHandoffQueue();
  assert(claimedMediaRendered(), 'bridging refresh removed claimed media panel');

  handoffQueueStatus = 'cancelled';
  await refetchHandoffQueue();
  await waitFor(() => assert(!claimedMediaRendered(), 'remote terminal refresh left panel rendered'));
  unmount();

  return {
    survivedStaleAbsence,
    remoteTerminalCleared: !claimedMediaRendered(),
  };
}

async function runHandoffFirstFreshPostClaimDisappearanceRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  handoffClaimUpdatesQueue = false;
  handoffQueueMode = 'delayed';
  await claimRenderedHandoff();
  await waitFor(() =>
    assert(delayedHandoffQueueResponses.length > 0, 'post-claim queue refresh was not delayed')
  );

  handoffMediaTicketMode = 'delayed';
  buttonNamed('Start WebRTC').click();
  await waitFor(() => assertEqual(handoffMediaTicketPosts, 1, 'delayed renewal was not requested'));

  handoffQueueMode = 'default';
  resolveDelayedHandoffQueues(handoffQueueResponse([]));
  await waitFor(() =>
    assert(!claimedMediaRendered(), 'first fresh post-claim disappearance left panel rendered')
  );
  delayedMediaTicketResponses[0].resolve(mediaTicketResponse('ticket-after-remote-disappearance'));
  await nextTick();
  await waitFor(() => assertEqual(fakeSockets.length, 0, 'remote disappearance opened stale media'));
  const visibleRenewalError = document.body.innerText.includes('Media ticket renewal failed:');
  unmount();

  return {
    handoffMediaTicketPosts,
    socketCount: fakeSockets.length,
    visibleRenewalError,
  };
}

async function runHandoffFailedPostClaimRefreshRegressionTest() {
  installMocks();
  await renderHandoffsQueue();
  assert(queryClient, 'query client was not mounted');
  queryClient.setQueryData(['calls', 'handoffs', 'est-browser'], { items: [] });
  handoffClaimUpdatesQueue = false;
  handoffQueueMode = 'error';
  await claimRenderedHandoff();
  await nextTick();
  assert(claimedMediaRendered(), 'failed post-claim refresh treated cached empty data as terminal');

  handoffQueueMode = 'default';
  handoffQueueOmitNext = true;
  await refetchHandoffQueue();
  await waitFor(() =>
    assert(!claimedMediaRendered(), 'later successful empty queue did not clear handoff')
  );
  unmount();

  return {
    failedRefreshPreservedClaim: true,
    laterSuccessClearedClaim: !claimedMediaRendered(),
  };
}

async function runWebRTCSignalingRegressionTest() {
  installMocks();
  mount();

  const lateMedia = await runLateMediaScenario();
  const commandReadiness = await runCommandReadinessScenario();
  const connectedCommand = await runConnectedCommandScenario();
  const commandSendFailure = await runCommandSendFailureScenario();
  const unmuteAckDependency = await runUnmuteAckDependencyScenario();
  const staleSocket = await runStaleSocketScenario();
  const inFlightSignal = await runInFlightSignalScenario();
  const engineError = await runEngineErrorScenario();
  const staleEngineError = await runStaleEngineErrorScenario();
  const staleTrack = await runStaleTrackScenario();
  const socketCleanup = await runSocketCleanupScenario();
  const openFailure = await runOpenFailureScenario();
  const connectionGate = await runConnectionGateScenario();
  unmount();

  return {
    lateMedia,
    commandReadiness,
    connectedCommand,
    commandSendFailure,
    unmuteAckDependency,
    staleSocket,
    inFlightSignal,
    engineError,
    staleEngineError,
    staleTrack,
    socketCleanup,
    openFailure,
    connectionGate,
    unhandledRejections,
  };
}

declare global {
  interface Window {
    runWebRTCSignalingRegressionTest: () => Promise<unknown>;
    runHandoffsQueueReadinessRegressionTest: () => Promise<unknown>;
    runHandoffTicketRenewalRetryRegressionTest: () => Promise<unknown>;
    runHandoffTicketRenewalStaleRegressionTest: () => Promise<unknown>;
    runHandoffTicketRenewalDoubleClickRegressionTest: () => Promise<unknown>;
    runHandoffTicketRenewalFailureRegressionTest: () => Promise<unknown>;
    runHandoffTicketExpiredRegressionTest: () => Promise<unknown>;
    runHandoffTicketMismatchedRegressionTest: () => Promise<unknown>;
    runHandoffLocalTerminalLifecycleRegressionTest: () => Promise<unknown>;
    runHandoffPendingTerminalInvalidationRegressionTest: () => Promise<unknown>;
    runHandoffDelayedClaimLifecycleRegressionTest: () => Promise<unknown>;
    runHandoffRemoteTerminalLifecycleRegressionTest: () => Promise<unknown>;
    runHandoffFirstFreshPostClaimDisappearanceRegressionTest: () => Promise<unknown>;
    runHandoffFailedPostClaimRefreshRegressionTest: () => Promise<unknown>;
  }
}

window.runWebRTCSignalingRegressionTest = runWebRTCSignalingRegressionTest;
window.runHandoffsQueueReadinessRegressionTest = runHandoffsQueueReadinessRegressionTest;
window.runHandoffTicketRenewalRetryRegressionTest = runHandoffTicketRenewalRetryRegressionTest;
window.runHandoffTicketRenewalStaleRegressionTest = runHandoffTicketRenewalStaleRegressionTest;
window.runHandoffTicketRenewalDoubleClickRegressionTest = runHandoffTicketRenewalDoubleClickRegressionTest;
window.runHandoffTicketRenewalFailureRegressionTest = runHandoffTicketRenewalFailureRegressionTest;
window.runHandoffTicketExpiredRegressionTest = runHandoffTicketExpiredRegressionTest;
window.runHandoffTicketMismatchedRegressionTest = runHandoffTicketMismatchedRegressionTest;
window.runHandoffLocalTerminalLifecycleRegressionTest = runHandoffLocalTerminalLifecycleRegressionTest;
window.runHandoffPendingTerminalInvalidationRegressionTest =
  runHandoffPendingTerminalInvalidationRegressionTest;
window.runHandoffDelayedClaimLifecycleRegressionTest = runHandoffDelayedClaimLifecycleRegressionTest;
window.runHandoffRemoteTerminalLifecycleRegressionTest = runHandoffRemoteTerminalLifecycleRegressionTest;
window.runHandoffFirstFreshPostClaimDisappearanceRegressionTest =
  runHandoffFirstFreshPostClaimDisappearanceRegressionTest;
window.runHandoffFailedPostClaimRefreshRegressionTest =
  runHandoffFailedPostClaimRefreshRegressionTest;
