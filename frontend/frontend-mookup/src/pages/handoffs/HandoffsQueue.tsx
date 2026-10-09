import { useCallback, useEffect, useRef, useState } from 'react';
import { Headphones, Loader2, Mic, MicOff, PhoneForwarded, Wifi } from 'lucide-react';
import {
  useCancelHandoff,
  useClaimHandoff,
  useCreateOperatorSession,
  useDeclineHandoff,
  useHandoffQueue,
  useRenewHandoffMediaTicket,
} from '../../api/hooks/useCalls';
import { ApiError } from '../../api/client';
import { useWebRTCSignaling } from '../../api/hooks/useWebRTCSignaling';
import {
  buildTicketWebSocketUrl,
  type CallHandoffResponse,
  type HandoffQueueItem,
} from '../../api/services/calls';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Badge } from '../../components/ui/badge';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';

const CLAIMED_QUEUE_STATUSES = new Set(['claimed', 'bridging']);
const TERMINAL_HANDOFF_STATUSES = new Set([
  'cancelled',
  'completed',
  'declined',
  'expired',
  'failed',
  'fallback_failed',
]);

type PostClaimQueueState = {
  handoffId: string;
  generation: number;
  establishmentId: string;
  state: 'refreshing' | 'confirmed' | 'unknown';
  failedAt: number | null;
};

const HandoffsQueue = () => {
  const establishmentId = useEstablishmentId();
  const { data, dataUpdatedAt, isLoading, error, refetch: refetchHandoffQueue } =
    useHandoffQueue(establishmentId);
  const createOperatorSession = useCreateOperatorSession(establishmentId);
  const claimHandoff = useClaimHandoff(establishmentId);
  const renewHandoffMediaTicket = useRenewHandoffMediaTicket(establishmentId);
  const declineHandoff = useDeclineHandoff(establishmentId);
  const cancelHandoff = useCancelHandoff(establishmentId);
  const [operatorSessionId, setOperatorSessionId] = useState<string | null>(null);
  const [displayName, setDisplayName] = useState('');
  const [declineReason, setDeclineReason] = useState('Operator unavailable');
  const [claimed, setClaimed] = useState<CallHandoffResponse | null>(null);
  const [mediaTicketError, setMediaTicketError] = useState<string | null>(null);
  const media = useWebRTCSignaling();
  const connectionAttemptRef = useRef(0);
  const claimGenerationRef = useRef(0);
  const mediaStartInFlightRef = useRef(false);
  const claimedRef = useRef<CallHandoffResponse | null>(null);
  const postClaimQueueRef = useRef<PostClaimQueueState | null>(null);
  const establishmentIdRef = useRef<string | null | undefined>(establishmentId);

  const getMediaTicketErrorMessage = (err: unknown) => {
    if (err instanceof ApiError && err.data && typeof err.data === 'object') {
      const detail = (err.data as { detail?: unknown }).detail;
      if (detail && typeof detail === 'object') {
        const message = (detail as { message?: unknown }).message;
        if (typeof message === 'string' && message) {
          return `${err.message}: ${message}`;
        }
      }
      if (typeof detail === 'string' && detail) {
        return `${err.message}: ${detail}`;
      }
    }
    return err instanceof Error ? err.message : 'Media ticket renewal failed';
  };

  const registerOperator = async (status: 'available' | 'busy' | 'offline') => {
    const requestedEstablishmentId = establishmentIdRef.current;
    const generation = claimGenerationRef.current;
    const session = await createOperatorSession.mutateAsync({
      status,
      display_name: displayName || undefined,
    });
    if (
      !requestedEstablishmentId ||
      establishmentIdRef.current !== requestedEstablishmentId ||
      claimGenerationRef.current !== generation
    ) {
      return;
    }
    setOperatorSessionId(session.operator_session_id);
  };

  const invalidateMediaAttempt = useCallback(() => {
    connectionAttemptRef.current += 1;
    mediaStartInFlightRef.current = false;
  }, []);

  const clearClaimedHandoff = useCallback(
    (handoffId: string) => {
      if (claimedRef.current?.handoff_id !== handoffId) return;
      claimGenerationRef.current += 1;
      invalidateMediaAttempt();
      claimedRef.current = null;
      setClaimed(null);
      setMediaTicketError(null);
      media.stop();
      postClaimQueueRef.current = null;
    },
    [invalidateMediaAttempt, media.stop]
  );

  const markQueueConfirmed = useCallback(
    (handoffId: string, generation = claimGenerationRef.current) => {
      const currentEstablishmentId = establishmentIdRef.current;
      if (!currentEstablishmentId) return;
      postClaimQueueRef.current = {
        handoffId,
        generation,
        establishmentId: currentEstablishmentId,
        state: 'confirmed',
        failedAt: null,
      };
    },
    []
  );

  const reconcileQueueItems = useCallback(
    (
      handoffId: string,
      items: HandoffQueueItem[],
      options: { authoritativeMissing: boolean; dataUpdatedAt?: number } = {
        authoritativeMissing: false,
      }
    ) => {
      const queueItem = items.find((item) => item.handoff_id === handoffId);
      if (!queueItem) {
        const postClaimQueue = postClaimQueueRef.current;
        const hasFreshPostClaimFailure =
          postClaimQueue?.state === 'unknown' &&
          postClaimQueue.failedAt !== null &&
          options.dataUpdatedAt !== undefined &&
          options.dataUpdatedAt > postClaimQueue.failedAt;

        if (
          options.authoritativeMissing ||
          postClaimQueue?.state === 'confirmed' ||
          hasFreshPostClaimFailure
        ) {
          clearClaimedHandoff(handoffId);
        }
        return;
      }

      if (TERMINAL_HANDOFF_STATUSES.has(queueItem.status)) {
        clearClaimedHandoff(handoffId);
        return;
      }

      if (CLAIMED_QUEUE_STATUSES.has(queueItem.status)) {
        markQueueConfirmed(handoffId);
      }
    },
    [clearClaimedHandoff, markQueueConfirmed]
  );

  const claim = async (handoffId: string) => {
    const generation = claimGenerationRef.current + 1;
    claimGenerationRef.current = generation;
    invalidateMediaAttempt();
    mediaStartInFlightRef.current = false;
    media.stop();
    setMediaTicketError(null);
    postClaimQueueRef.current = null;
    const attemptedEstablishmentId = establishmentIdRef.current;
    const isCurrentClaimAttempt = () =>
      claimGenerationRef.current === generation &&
      Boolean(attemptedEstablishmentId) &&
      establishmentIdRef.current === attemptedEstablishmentId;

    let sessionId = operatorSessionId;
    if (!sessionId) {
      const session = await createOperatorSession.mutateAsync({
        status: 'available',
        display_name: displayName || undefined,
      });
      if (!isCurrentClaimAttempt()) return;
      sessionId = session.operator_session_id;
      setOperatorSessionId(sessionId);
    }

    const claimedHandoff = await claimHandoff.mutateAsync({
      handoffId,
      operator_session_id: sessionId,
    });
    if (!isCurrentClaimAttempt() || claimedHandoff.handoff_id !== handoffId) return;

    claimedRef.current = claimedHandoff;
    setClaimed(claimedHandoff);
    postClaimQueueRef.current = {
      handoffId,
      generation,
      establishmentId: attemptedEstablishmentId as string,
      state: 'refreshing',
      failedAt: null,
    };
    void refetchHandoffQueue({ cancelRefetch: true })
      .then((result) => {
        if (
          !isCurrentClaimAttempt() ||
          claimedRef.current?.handoff_id !== handoffId ||
          postClaimQueueRef.current?.generation !== generation
        ) {
          return;
        }
        if (!result.isSuccess) {
          postClaimQueueRef.current = {
            handoffId,
            generation,
            establishmentId: attemptedEstablishmentId as string,
            state: 'unknown',
            failedAt: Date.now(),
          };
          return;
        }
        reconcileQueueItems(handoffId, result.data?.items ?? [], { authoritativeMissing: true });
      })
      .catch(() => {
        if (
          isCurrentClaimAttempt() &&
          claimedRef.current?.handoff_id === handoffId &&
          postClaimQueueRef.current?.generation === generation
        ) {
          postClaimQueueRef.current = {
            handoffId,
            generation,
            establishmentId: attemptedEstablishmentId as string,
            state: 'unknown',
            failedAt: Date.now(),
          };
        }
      });
  };

  const startBrowserMedia = async () => {
    if (!claimed || mediaStartInFlightRef.current) return;

    const attemptId = connectionAttemptRef.current + 1;
    connectionAttemptRef.current = attemptId;
    const handoffId = claimed.handoff_id;
    const attemptedEstablishmentId = establishmentIdRef.current;
    mediaStartInFlightRef.current = true;
    setMediaTicketError(null);
    media.stop();

    try {
      const renewed = await renewHandoffMediaTicket.mutateAsync(handoffId);
      if (
        connectionAttemptRef.current !== attemptId ||
        !attemptedEstablishmentId ||
        establishmentIdRef.current !== attemptedEstablishmentId ||
        claimedRef.current?.handoff_id !== handoffId
      ) {
        return;
      }

      if (renewed.handoff_id !== handoffId) {
        setMediaTicketError('Media ticket renewal returned a different handoff.');
        return;
      }

      const renewedWsUrl = buildTicketWebSocketUrl(renewed.signaling_url, renewed.media_ticket);
      if (!renewedWsUrl) {
        setMediaTicketError('Media ticket renewal did not return a signaling URL and ticket.');
        return;
      }

      setClaimed(renewed);
      await media.start({ wsUrl: renewedWsUrl, turn: renewed.turn });
    } catch (err) {
      if (connectionAttemptRef.current !== attemptId) return;
      setMediaTicketError(getMediaTicketErrorMessage(err));
    } finally {
      if (connectionAttemptRef.current === attemptId) {
        mediaStartInFlightRef.current = false;
      }
    }
  };

  const endBrowserMedia = useCallback(() => {
    invalidateMediaAttempt();
    media.stop();
  }, [invalidateMediaAttempt, media.stop]);

  useEffect(() => {
    claimedRef.current = claimed;
  }, [claimed]);

  useEffect(() => {
    establishmentIdRef.current = establishmentId;
  }, [establishmentId]);

  useEffect(() => {
    claimGenerationRef.current += 1;
    invalidateMediaAttempt();
    setClaimed(null);
    setMediaTicketError(null);
    setOperatorSessionId(null);
    postClaimQueueRef.current = null;
    media.stop();
    return () => {
      claimGenerationRef.current += 1;
      invalidateMediaAttempt();
    };
  }, [establishmentId, invalidateMediaAttempt, media.stop]);

  const queue = data?.items ?? [];
  const wsUrl = buildTicketWebSocketUrl(claimed?.signaling_url, claimed?.media_ticket);
  const bridgeReady = media.status === 'connected';
  const takeoverAcknowledged = media.ackedCommands.includes('takeover');
  const mutationError =
    createOperatorSession.error ||
    claimHandoff.error ||
    renewHandoffMediaTicket.error ||
    declineHandoff.error ||
    cancelHandoff.error;
  const mediaStartPending =
    renewHandoffMediaTicket.isPending ||
    media.status === 'requesting_media' ||
    media.status === 'connecting' ||
    media.status === 'negotiating';

  useEffect(() => {
    if (!claimed) return;

    reconcileQueueItems(claimed.handoff_id, queue, { authoritativeMissing: false, dataUpdatedAt });
  }, [claimed, dataUpdatedAt, queue, reconcileQueueItems]);

  const decline = async (handoffId: string) => {
    await declineHandoff.mutateAsync({ handoffId, reason: declineReason });
    clearClaimedHandoff(handoffId);
  };

  const cancel = async (handoffId: string) => {
    await cancelHandoff.mutateAsync(handoffId);
    clearClaimedHandoff(handoffId);
  };

  return (
    <div className="section">
      <div className="section-title">
        <h2>
          <Headphones size={20} style={{ marginRight: 8 }} />
          Handoff queue
        </h2>
      </div>

      {!establishmentId && <div className="card">Select an establishment to view handoffs.</div>}

      <div className="card" style={{ display: 'grid', gap: 12 }}>
        <div className="section-title">
          <div>
            <h3 style={{ margin: 0 }}>Operator session</h3>
            <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>
              Required before claiming warm-browser handoffs.
            </p>
          </div>
          {operatorSessionId && <Badge variant="outline">{operatorSessionId}</Badge>}
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <Input
            value={displayName}
            onChange={(event) => setDisplayName(event.target.value)}
            placeholder="Display name"
            style={{ maxWidth: 260 }}
          />
          <Button
            type="button"
            onClick={() => registerOperator('available')}
            disabled={!establishmentId || createOperatorSession.isPending}
          >
            Available
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={() => registerOperator('offline')}
            disabled={!establishmentId || createOperatorSession.isPending}
          >
            Offline
          </Button>
        </div>
      </div>

      {isLoading && (
        <div className="card" style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          <Loader2 className="animate-spin" size={18} />
          Loading handoff queue...
        </div>
      )}
      {error && (
        <div className="card" style={{ color: 'var(--danger)' }}>
          Handoff queue unavailable: {error.message}
        </div>
      )}
      {mutationError && (
        <div className="card" style={{ color: 'var(--danger)' }}>
          Operation failed: {mutationError.message}
        </div>
      )}

      {claimed && (
        <div className="card" style={{ display: 'grid', gap: 12, borderColor: 'rgba(34,197,94,0.35)' }}>
          <h3 style={{ margin: 0, display: 'flex', gap: 8, alignItems: 'center' }}>
            <PhoneForwarded size={18} />
            Claimed handoff media
          </h3>
          <div className="grid-2">
            <div>
              <small>Media session</small>
              <strong>{claimed.media_session_id || 'not returned'}</strong>
            </div>
            <div>
              <small>Ticket expires</small>
              <strong>{claimed.media_ticket_expires_at || claimed.expires_at}</strong>
            </div>
          </div>
          <div>
            <small>Signaling WebSocket</small>
            <code style={{ display: 'block', wordBreak: 'break-all' }}>
              {wsUrl || 'signaling URL or ticket was not returned'}
            </code>
          </div>
          <div style={{ display: 'grid', gap: 8 }}>
            <small>Browser media</small>
            <audio ref={media.remoteAudioRef} autoPlay playsInline controls />
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              <Button
                type="button"
                onClick={startBrowserMedia}
                disabled={!claimed || mediaStartPending || bridgeReady}
              >
                {bridgeReady ? 'WebRTC active' : 'Start WebRTC'}
              </Button>
              <Button type="button" variant="outline" onClick={endBrowserMedia}>
                End session
              </Button>
              <Badge variant={media.status === 'error' ? 'destructive' : 'outline'}>
                {media.status}
              </Badge>
              <Badge variant={media.operatorAudioActive ? 'default' : 'outline'}>
                {media.operatorAudioActive ? (
                  <>
                    <Mic size={12} /> operator mic live
                  </>
                ) : (
                  <>
                    <MicOff size={12} /> operator mic guarded
                  </>
                )}
              </Badge>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              <Button
                type="button"
                variant="outline"
                onClick={() => media.sendCommand('intro_complete')}
                disabled={!bridgeReady}
              >
                Intro complete
              </Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => media.sendCommand('takeover')}
                disabled={!bridgeReady}
              >
                Takeover
              </Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => media.sendCommand('unmute')}
                disabled={!bridgeReady || !takeoverAcknowledged}
              >
                Unmute mic
              </Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => media.sendCommand('mute')}
                disabled={!bridgeReady}
              >
                Mute mic
              </Button>
              <Button
                type="button"
                variant="destructive"
                onClick={() => {
                  media.sendCommand('hangup');
                  media.stop();
                }}
                disabled={!bridgeReady}
              >
                Hangup bridge
              </Button>
            </div>
            <div style={{ color: 'var(--muted)' }}>
              Bridge state: {media.operatorState}; last ack: {media.lastAck || 'none'}. Mic is
              only considered live after takeover and unmute are acknowledged by signaling.
            </div>
            {media.error && (
              <div style={{ color: 'var(--danger)' }}>Browser media failed: {media.error}</div>
            )}
            {mediaTicketError && (
              <div style={{ color: 'var(--danger)' }}>
                Media ticket renewal failed: {mediaTicketError}
              </div>
            )}
          </div>
        </div>
      )}

      <div className="card">
        <div className="section-title">
          <h3 style={{ margin: 0 }}>Active handoffs</h3>
          <Badge variant="outline">{queue.length}</Badge>
        </div>
        <p style={{ color: 'var(--muted)', marginTop: 0 }}>
          Auto-refreshes every 5 seconds while this page is open.
        </p>
        <div style={{ display: 'grid', gap: 8 }}>
          {queue.map((item) => (
            <div key={item.handoff_id} className="list-row" style={{ alignItems: 'start' }}>
              <div>
                <strong>{item.call_id}</strong>
                <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>
                  {item.reason || item.fallback_mode} · expires {item.expires_at}
                </p>
                <div style={{ display: 'flex', gap: 6, marginTop: 8, flexWrap: 'wrap' }}>
                  <Badge>{item.status}</Badge>
                  <Badge variant="outline">{item.mode}</Badge>
                  {item.media_session_id && (
                    <Badge variant="outline">
                      <Wifi size={12} /> media
                    </Badge>
                  )}
                </div>
              </div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                <Button
                  type="button"
                  size="sm"
                  onClick={() => claim(item.handoff_id)}
                  disabled={claimHandoff.isPending || createOperatorSession.isPending}
                >
                  Claim
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() =>
                    void decline(item.handoff_id)
                  }
                  disabled={declineHandoff.isPending}
                >
                  Decline
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="destructive"
                  onClick={() => void cancel(item.handoff_id)}
                  disabled={cancelHandoff.isPending}
                >
                  Cancel
                </Button>
              </div>
            </div>
          ))}
          {queue.length === 0 && <p style={{ color: 'var(--muted)' }}>No active handoffs.</p>}
        </div>
        <div style={{ marginTop: 16 }}>
          <Input
            value={declineReason}
            onChange={(event) => setDeclineReason(event.target.value)}
            placeholder="Decline reason"
          />
        </div>
      </div>
    </div>
  );
};

export default HandoffsQueue;
