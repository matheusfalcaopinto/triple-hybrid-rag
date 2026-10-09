import { useCallback, useEffect, useRef, useState } from 'react';

type SignalingStatus =
  | 'idle'
  | 'requesting_media'
  | 'connecting'
  | 'negotiating'
  | 'connected'
  | 'closed'
  | 'error';

type OperatorCommand = 'intro_complete' | 'mute' | 'unmute' | 'takeover' | 'hangup';

type OperatorState =
  | 'idle'
  | 'intro_pending'
  | 'operator_muted'
  | 'muted'
  | 'takeover_ready'
  | 'live'
  | 'ended'
  | 'hangup_requested';

type IceServerInput = {
  urls?: string | string[];
  username?: string;
  credential?: string;
};

interface UseWebRTCSignalingResult {
  status: SignalingStatus;
  operatorState: OperatorState;
  operatorAudioActive: boolean;
  sentCommands: OperatorCommand[];
  ackedCommands: OperatorCommand[];
  lastAck: string | null;
  error: string | null;
  remoteAudioRef: (node: HTMLAudioElement | null) => void;
  start: (input: { wsUrl: string; turn?: Record<string, unknown> | null }) => Promise<void>;
  sendCommand: (command: OperatorCommand) => void;
  stop: () => void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function normalizeIceServers(turn?: Record<string, unknown> | null): RTCIceServer[] {
  const servers: RTCIceServer[] = [{ urls: 'stun:stun.l.google.com:19302' }];
  if (!turn) return servers;

  const rawServers = turn.iceServers ?? turn.ice_servers;
  if (Array.isArray(rawServers)) {
    rawServers.forEach((server) => {
      if (!isRecord(server)) return;
      const candidate = server as IceServerInput;
      if (candidate.urls) {
        servers.push({
          urls: candidate.urls,
          username: candidate.username,
          credential: candidate.credential,
        });
      }
    });
    return servers;
  }

  const candidate = turn as IceServerInput;
  if (candidate.urls) {
    servers.push({
      urls: candidate.urls,
      username: candidate.username,
      credential: candidate.credential,
    });
  }
  return servers;
}

function parseSignalingMessage(data: unknown): Record<string, unknown> | null {
  if (typeof data === 'string') {
    try {
      const parsed: unknown = JSON.parse(data);
      return isRecord(parsed) ? parsed : null;
    } catch {
      return null;
    }
  }
  return isRecord(data) ? data : null;
}

function unwrapPayload(message: Record<string, unknown>): Record<string, unknown> {
  const payload = message.payload ?? message.data;
  return isRecord(payload) ? payload : message;
}

function candidateFromPayload(payload: Record<string, unknown>): RTCIceCandidateInit | null {
  const candidate = payload.candidate;
  if (isRecord(candidate)) return candidate as RTCIceCandidateInit;
  if (typeof candidate === 'string') {
    return {
      candidate,
      sdpMid: typeof payload.sdpMid === 'string' ? payload.sdpMid : undefined,
      sdpMLineIndex:
        typeof payload.sdpMLineIndex === 'number' ? payload.sdpMLineIndex : undefined,
    };
  }
  return null;
}

function getBridgeCommand(value: unknown): OperatorCommand | null {
  if (typeof value !== 'string') return null;
  const command = value.toLowerCase();
  if (
    command === 'intro_complete' ||
    command === 'mute' ||
    command === 'unmute' ||
    command === 'takeover' ||
    command === 'hangup'
  ) {
    return command;
  }
  return null;
}

function getOperatorState(value: unknown): OperatorState | null {
  if (typeof value !== 'string') return null;
  const state = value.toLowerCase();
  if (
    state === 'idle' ||
    state === 'intro_pending' ||
    state === 'operator_muted' ||
    state === 'muted' ||
    state === 'takeover_ready' ||
    state === 'live' ||
    state === 'ended' ||
    state === 'hangup_requested'
  ) {
    return state;
  }
  return null;
}

function formatSignalingError(payload: Record<string, unknown>): string {
  const code = typeof payload.error === 'string' ? payload.error : 'signaling_error';
  if (code === 'webrtc_unavailable') return 'WebRTC unavailable';
  const safeCode = code.replace(/[^a-zA-Z0-9_-]/g, '').replace(/[_-]+/g, ' ');
  return safeCode ? `Signaling error: ${safeCode}` : 'Signaling error';
}

export function useWebRTCSignaling(): UseWebRTCSignalingResult {
  const [status, setStatus] = useState<SignalingStatus>('idle');
  const [operatorState, setOperatorState] = useState<OperatorState>('idle');
  const [sentCommands, setSentCommands] = useState<OperatorCommand[]>([]);
  const [ackedCommands, setAckedCommands] = useState<OperatorCommand[]>([]);
  const [lastAck, setLastAck] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const peerRef = useRef<RTCPeerConnection | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const localStreamRef = useRef<MediaStream | null>(null);
  const remoteStreamRef = useRef<MediaStream | null>(null);
  const remoteAudioRefValue = useRef<HTMLAudioElement | null>(null);
  const sessionIdRef = useRef(0);
  const statusRef = useRef<SignalingStatus>('idle');
  const ackedCommandsRef = useRef<OperatorCommand[]>([]);

  const setSignalingStatus = useCallback((nextStatus: SignalingStatus) => {
    statusRef.current = nextStatus;
    setStatus(nextStatus);
  }, []);

  const updateSignalingStatus = useCallback(
    (updater: (current: SignalingStatus) => SignalingStatus) => {
      setStatus((current) => {
        const nextStatus = updater(current);
        statusRef.current = nextStatus;
        return nextStatus;
      });
    },
    []
  );

  const updateAckedCommands = useCallback(
    (updater: (current: OperatorCommand[]) => OperatorCommand[]) => {
      setAckedCommands((current) => {
        const nextCommands = updater(current);
        ackedCommandsRef.current = nextCommands;
        return nextCommands;
      });
    },
    []
  );

  const attachRemoteStream = useCallback(() => {
    if (remoteAudioRefValue.current && remoteStreamRef.current) {
      remoteAudioRefValue.current.srcObject = remoteStreamRef.current;
    }
  }, []);

  const remoteAudioRef = useCallback(
    (node: HTMLAudioElement | null) => {
      remoteAudioRefValue.current = node;
      attachRemoteStream();
    },
    [attachRemoteStream]
  );

  const cleanup = useCallback((sessionId?: number) => {
    if (sessionId !== undefined && sessionIdRef.current !== sessionId) return;

    const socket = socketRef.current;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      if (socket.readyState !== WebSocket.CLOSED && socket.readyState !== WebSocket.CLOSING) {
        socket.close();
      }
    }
    socketRef.current = null;

    const peer = peerRef.current;
    if (peer) {
      peer.ontrack = null;
      peer.onicecandidate = null;
      peer.onconnectionstatechange = null;
      peer.close();
    }
    peerRef.current = null;

    localStreamRef.current?.getTracks().forEach((track) => track.stop());
    localStreamRef.current = null;
    remoteStreamRef.current?.getTracks().forEach((track) => track.stop());
    remoteStreamRef.current = null;
    if (remoteAudioRefValue.current) {
      remoteAudioRefValue.current.srcObject = null;
    }
  }, []);

  const stop = useCallback(() => {
    sessionIdRef.current += 1;
    cleanup();
    setSignalingStatus('closed');
    setOperatorState('idle');
    setSentCommands([]);
    ackedCommandsRef.current = [];
    setAckedCommands([]);
    setLastAck(null);
  }, [cleanup, setSignalingStatus]);

  const sendJson = useCallback(
    (message: Record<string, unknown>) => {
      const socket = socketRef.current;
      if (!socket || socket.readyState !== WebSocket.OPEN) return false;
      try {
        socket.send(JSON.stringify(message));
        return true;
      } catch {
        setError('Signaling WebSocket failed');
        cleanup();
        setSignalingStatus('error');
        return false;
      }
    },
    [cleanup, setSignalingStatus]
  );

  const sendCommand = useCallback(
    (command: OperatorCommand) => {
      if (statusRef.current !== 'connected') return;
      if (command === 'unmute' && !ackedCommandsRef.current.includes('takeover')) return;
      if (!sendJson({ type: command })) return;
      setSentCommands((current) =>
        current.includes(command) ? current : [...current, command]
      );
      setLastAck(null);

      if (command === 'mute') {
        setOperatorState('muted');
        updateAckedCommands((current) => current.filter((item) => item !== 'unmute'));
      }
      if (command === 'hangup') {
        setOperatorState('hangup_requested');
      }
    },
    [sendJson, updateAckedCommands]
  );

  const handleSignal = useCallback(
    async (sessionId: number, raw: unknown) => {
      if (sessionIdRef.current !== sessionId) return;

      const message = parseSignalingMessage(raw);
      if (!message) return;
      const payload = unwrapPayload(message);
      const type = String(message.type ?? payload.type ?? '').toLowerCase();
      const peer = peerRef.current;
      const ackedCommand = getBridgeCommand(message.ack ?? payload.ack);
      const nextOperatorState = getOperatorState(message.state ?? payload.state);
      if (type === 'error' || payload.type === 'error' || typeof payload.error === 'string') {
        setError(formatSignalingError(payload));
        cleanup(sessionId);
        setSignalingStatus('error');
        return;
      }
      const acceptedAck =
        ackedCommand && (ackedCommand !== 'unmute' || ackedCommandsRef.current.includes('takeover'))
          ? ackedCommand
          : null;
      const willHaveTakeoverAck =
        ackedCommandsRef.current.includes('takeover') || acceptedAck === 'takeover';
      const willHaveUnmuteAck =
        ackedCommandsRef.current.includes('unmute') || acceptedAck === 'unmute';
      if (
        nextOperatorState &&
        (nextOperatorState !== 'live' || (willHaveTakeoverAck && willHaveUnmuteAck))
      ) {
        setOperatorState(nextOperatorState);
      }
      if (acceptedAck) {
        setLastAck(acceptedAck);
        updateAckedCommands((current) =>
          current.includes(acceptedAck) ? current : [...current, acceptedAck]
        );
        if (acceptedAck === 'mute') {
          updateAckedCommands((current) => current.filter((item) => item !== 'unmute'));
          setOperatorState('muted');
        }
        if (acceptedAck === 'unmute') {
          setOperatorState((current) =>
            current === 'takeover_ready' || current === 'muted' ? 'live' : current
          );
        }
      }
      if (!peer) return;

      if (type.includes('answer') || payload.type === 'answer') {
        const sdp = typeof payload.sdp === 'string' ? payload.sdp : undefined;
        if (sdp && peer.signalingState !== 'stable') {
          await peer.setRemoteDescription({ type: 'answer', sdp });
          if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
        }
        return;
      }

      if (type.includes('offer') || payload.type === 'offer') {
        const sdp = typeof payload.sdp === 'string' ? payload.sdp : undefined;
        if (!sdp) return;
        await peer.setRemoteDescription({ type: 'offer', sdp });
        if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
        const answer = await peer.createAnswer();
        if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
        await peer.setLocalDescription(answer);
        if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
        sendJson({ type: 'answer', sdp: answer.sdp });
        return;
      }

      if (type.includes('ice') || type.includes('candidate') || payload.candidate) {
        const candidate = candidateFromPayload(payload);
        if (candidate) {
          await peer.addIceCandidate(candidate);
        }
      }
    },
    [cleanup, sendJson, setSignalingStatus, updateAckedCommands]
  );

  const start = useCallback(
    async ({ wsUrl, turn }: { wsUrl: string; turn?: Record<string, unknown> | null }) => {
      const sessionId = sessionIdRef.current + 1;
      sessionIdRef.current = sessionId;
      cleanup();
      setError(null);
      setOperatorState('idle');
      setSentCommands([]);
      ackedCommandsRef.current = [];
      setAckedCommands([]);
      setLastAck(null);
      setSignalingStatus('requesting_media');

      try {
        const localStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (sessionIdRef.current !== sessionId) {
          localStream.getTracks().forEach((track) => track.stop());
          return;
        }
        localStreamRef.current = localStream;

        const peer = new RTCPeerConnection({ iceServers: normalizeIceServers(turn) });
        peerRef.current = peer;
        const remoteStream = new MediaStream();
        remoteStreamRef.current = remoteStream;
        attachRemoteStream();

        localStream.getTracks().forEach((track) => peer.addTrack(track, localStream));
        peer.ontrack = (event) => {
          if (
            sessionIdRef.current !== sessionId ||
            peerRef.current !== peer ||
            remoteStreamRef.current !== remoteStream
          ) {
            return;
          }
          event.streams[0]?.getTracks().forEach((track) => {
            remoteStream.addTrack(track);
          });
          attachRemoteStream();
        };
        peer.onicecandidate = (event) => {
          if (sessionIdRef.current === sessionId && event.candidate) {
            sendJson({ type: 'ice', candidate: event.candidate.toJSON() });
          }
        };
        peer.onconnectionstatechange = () => {
          if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
          const connectionState = peer.connectionState;
          if (connectionState === 'connected') setSignalingStatus('connected');
          if (['closed', 'disconnected', 'failed'].includes(connectionState)) {
            cleanup(sessionId);
            setSignalingStatus(connectionState === 'failed' ? 'error' : 'closed');
          }
        };

        const socket = new WebSocket(wsUrl);
        socketRef.current = socket;
        setSignalingStatus('connecting');

        socket.onopen = async () => {
          try {
            if (sessionIdRef.current !== sessionId || socketRef.current !== socket) return;
            setSignalingStatus('negotiating');
            const offer = await peer.createOffer();
            if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
            await peer.setLocalDescription(offer);
            if (sessionIdRef.current !== sessionId || peerRef.current !== peer) return;
            sendJson({ type: 'offer', sdp: offer.sdp });
          } catch (err) {
            if (sessionIdRef.current !== sessionId || socketRef.current !== socket) return;
            setError(err instanceof Error ? err.message : 'Failed to open signaling session');
            cleanup(sessionId);
            setSignalingStatus('error');
          }
        };
        socket.onmessage = (event) => {
          void handleSignal(sessionId, event.data).catch((err: unknown) => {
            if (sessionIdRef.current !== sessionId || socketRef.current !== socket) return;
            setError(err instanceof Error ? err.message : 'Failed to process signaling message');
            cleanup(sessionId);
            setSignalingStatus('error');
          });
        };
        socket.onerror = () => {
          if (sessionIdRef.current !== sessionId || socketRef.current !== socket) return;
          setError('Signaling WebSocket failed');
          cleanup(sessionId);
          setSignalingStatus('error');
        };
        socket.onclose = () => {
          if (sessionIdRef.current !== sessionId || socketRef.current !== socket) return;
          cleanup(sessionId);
          updateSignalingStatus((current) => (current === 'error' ? current : 'closed'));
        };
      } catch (err) {
        if (sessionIdRef.current !== sessionId) return;
        setError(err instanceof Error ? err.message : 'Unable to start browser media session');
        cleanup(sessionId);
        setSignalingStatus('error');
      }
    },
    [attachRemoteStream, cleanup, handleSignal, sendJson, setSignalingStatus, updateSignalingStatus]
  );

  useEffect(() => stop, [stop]);

  const operatorAudioActive =
    sentCommands.includes('takeover') &&
    sentCommands.includes('unmute') &&
    ackedCommands.includes('takeover') &&
    ackedCommands.includes('unmute') &&
    !['idle', 'closed', 'error'].includes(status);

  return {
    status,
    operatorState,
    operatorAudioActive,
    sentCommands,
    ackedCommands,
    lastAck,
    error,
    remoteAudioRef,
    start,
    sendCommand,
    stop,
  };
}
