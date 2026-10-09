/**
 * Server-Sent Events hook for the control-plane real-time contract.
 */

import { useEffect, useMemo, useRef, useState, useCallback } from 'react';
import { useQueryClient, type Query, type QueryClient, type QueryKey } from '@tanstack/react-query';
import { config, API_URL } from '../../config';
import { useAuth } from '../../contexts';
import { ApiError, apiClient } from '../client';
import type { SSEEvent, CallStartedEvent, CallEndedEvent, TranscriptEvent } from '../types';

// Query key imports for invalidation
import { callKeys } from './useCalls';
import { dashboardKeys } from './useDashboard';
import { agentKeys } from './useAgents';

type SSEChannel = 'calls' | 'dashboard' | 'agents' | 'all';
type ConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error';
const MAX_TICKET_RETRY_ATTEMPTS = 3;

interface UseSSEOptions {
  channels?: SSEChannel[];
  onCallStarted?: (event: CallStartedEvent) => void;
  onCallEnded?: (event: CallEndedEvent) => void;
  onTranscript?: (event: TranscriptEvent) => void;
  onMetricUpdated?: (metric: string, value: unknown) => void;
  onEvent?: (event: SSEEvent) => void;
  enabled?: boolean;
}

interface UseSSEReturn {
  status: ConnectionStatus;
  lastEvent: SSEEvent | null;
  reconnect: () => void;
}

interface EventStreamTicket {
  ticket: string;
  expires_at: string;
  channels: SSEChannel[];
}

type EventCallbacks = Pick<
  UseSSEOptions,
  'onCallStarted' | 'onCallEnded' | 'onTranscript' | 'onMetricUpdated' | 'onEvent'
>;

export function buildEventStreamUrl(apiUrl: string, ticket: string): string {
  const params = new URLSearchParams();
  params.set('ticket', ticket);
  return `${apiUrl}/events/stream?${params.toString()}`;
}

function normalizeChannels(channels: SSEChannel[]): SSEChannel[] {
  const normalized = Array.from(new Set(channels)).sort();
  return normalized.length > 0 ? normalized : ['all'];
}

function isRetryableTicketError(error: unknown): boolean {
  return (
    !(error instanceof ApiError) ||
    error.status === 408 ||
    error.status === 429 ||
    error.status >= 500
  );
}

function getTicketRetryDelay(retryAttempt: number): number {
  const cappedBackoff = Math.min(2 ** Math.max(retryAttempt - 1, 0), 4);
  return config.sseReconnectDelay * cappedBackoff;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function queryDataBelongsToEstablishment(data: unknown, establishmentId: string): boolean {
  if (isRecord(data) && data.establishment_id === establishmentId) {
    return true;
  }
  if (isRecord(data) && Array.isArray(data.items)) {
    return data.items.some((item) => isRecord(item) && item.establishment_id === establishmentId);
  }
  return false;
}

function callQueryMatchesEstablishment(
  queryKey: readonly unknown[],
  data: unknown,
  establishmentId: string,
  callId?: string
): boolean {
  if (queryKey[0] !== 'calls') {
    return false;
  }

  if (queryKey[1] === 'list') {
    const filters = queryKey[2];
    return isRecord(filters) && filters.establishment_id === establishmentId;
  }

  if (queryKey[1] === 'handoffs') {
    return queryKey[2] === establishmentId;
  }

  if (queryKey[1] !== 'detail') {
    return false;
  }

  if (callId && queryKey[2] !== callId) {
    return false;
  }

  return (
    queryKey[3] === establishmentId ||
    queryKey[4] === establishmentId ||
    queryDataBelongsToEstablishment(data, establishmentId)
  );
}

function dashboardQueryMatchesEstablishment(
  queryKey: readonly unknown[],
  establishmentId: string
): boolean {
  if (queryKey[0] !== 'dashboard') {
    return false;
  }

  if (queryKey[1] === 'metrics' || queryKey[1] === 'agent-utilization') {
    return true;
  }

  return (
    (queryKey[1] === 'kpis' && queryKey[2] === establishmentId) ||
    (queryKey[1] === 'call-volume' && queryKey[2] === establishmentId)
  );
}

function agentQueryMatchesEstablishment(
  queryKey: readonly unknown[],
  data: unknown,
  establishmentId: string
): boolean {
  if (queryKey[0] !== 'agents') {
    return false;
  }
  return queryKey[2] === establishmentId || queryDataBelongsToEstablishment(data, establishmentId);
}

function invalidateCallQueriesForEstablishment(
  queryClient: QueryClient,
  establishmentId: string,
  callId?: string
) {
  invalidateQueriesWithInitialFetchReplay(
    queryClient,
    (query) => callQueryMatchesEstablishment(query.queryKey, query.state.data, establishmentId, callId)
  );
}

function invalidateDashboardQueriesForEstablishment(
  queryClient: QueryClient,
  establishmentId: string
) {
  invalidateQueriesWithInitialFetchReplay(
    queryClient,
    (query) => dashboardQueryMatchesEstablishment(query.queryKey, establishmentId)
  );
}

function invalidateAgentQueriesForEstablishment(queryClient: QueryClient, establishmentId: string) {
  invalidateQueriesWithInitialFetchReplay(
    queryClient,
    (query) => agentQueryMatchesEstablishment(query.queryKey, query.state.data, establishmentId)
  );
}

function invalidateQueriesWithInitialFetchReplay(
  queryClient: QueryClient,
  predicate: (query: Query) => boolean
) {
  const replayTargets = queryClient
    .getQueryCache()
    .findAll({ predicate })
    .filter((query) => query.state.fetchStatus === 'fetching' && query.state.data === undefined)
    .flatMap((query) => {
      const promise = query.promise;
      return promise ? [{ query, queryKey: query.queryKey, promise }] : [];
    });

  void queryClient.invalidateQueries({ predicate });
  for (const target of replayTargets) {
    // TanStack shares an in-flight initial read when data is still undefined, so
    // replay each captured query after its own old promise settles.
    void target.promise.then(
      () => replayQueryIfStillActiveAndMatched(queryClient, target.query, target.queryKey, predicate),
      () => replayQueryIfStillActiveAndMatched(queryClient, target.query, target.queryKey, predicate)
    );
  }
}

function replayQueryIfStillActiveAndMatched(
  queryClient: QueryClient,
  originalQuery: Query,
  queryKey: QueryKey,
  predicate: (query: Query) => boolean
) {
  const query = queryClient.getQueryCache().find({ queryKey, exact: true });
  if (
    query !== originalQuery ||
    query.state.fetchStatus !== 'idle' ||
    !query.isActive() ||
    !predicate(query)
  ) {
    return;
  }
  void queryClient.refetchQueries({ queryKey, exact: true, type: 'active' });
}

function reconcileConnectedQueries(
  queryClient: QueryClient,
  channels: SSEChannel[],
  establishmentId: string
) {
  const channelSet = new Set(channels);
  const includesAll = channelSet.has('all');

  if (includesAll || channelSet.has('calls')) {
    invalidateCallQueriesForEstablishment(queryClient, establishmentId);
  }

  if (includesAll || channelSet.has('dashboard')) {
    invalidateDashboardQueriesForEstablishment(queryClient, establishmentId);
  }

  if (includesAll || channelSet.has('agents')) {
    invalidateAgentQueriesForEstablishment(queryClient, establishmentId);
    queryClient.invalidateQueries({ queryKey: dashboardKeys.agentUtilization(), exact: true });
  }
}

/**
 * Hook for subscribing to real-time events via SSE
 */
export function useSSE(options: UseSSEOptions = {}): UseSSEReturn {
  const {
    channels = ['all'],
    onCallStarted,
    onCallEnded,
    onTranscript,
    onMetricUpdated,
    onEvent,
    enabled = true,
  } = options;

  const queryClient = useQueryClient();
  const { currentEstablishment } = useAuth();
  const establishmentId = currentEstablishment?.establishment_id ?? null;
  const channelKey = normalizeChannels(channels).join(',');
  const ticketChannels = useMemo(
    () => channelKey.split(',').filter(Boolean) as SSEChannel[],
    [channelKey]
  );
  const eventSourceRef = useRef<EventSource | null>(null);
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const connectionAttemptRef = useRef(0);
  const ticketFailureCountRef = useRef(0);
  const callbacksRef = useRef<EventCallbacks>({});

  const [status, setStatus] = useState<ConnectionStatus>('disconnected');
  const [lastEvent, setLastEvent] = useState<SSEEvent | null>(null);

  useEffect(() => {
    callbacksRef.current = {
      onCallStarted,
      onCallEnded,
      onTranscript,
      onMetricUpdated,
      onEvent,
    };
  }, [onCallStarted, onCallEnded, onTranscript, onMetricUpdated, onEvent]);

  useEffect(() => {
    ticketFailureCountRef.current = 0;
  }, [enabled, establishmentId, channelKey]);

  const requestTicket = useCallback(async (): Promise<EventStreamTicket> => {
    return apiClient.post<EventStreamTicket>(
      '/events/tickets',
      { channels: ticketChannels },
      establishmentId ? { params: { establishment_id: establishmentId } } : undefined
    );
  }, [establishmentId, ticketChannels]);

  const buildUrl = useCallback((ticket: string) => buildEventStreamUrl(API_URL, ticket), []);

  // Handle incoming events
  const handleEvent = useCallback(
    (eventType: string, data: unknown) => {
      const event: SSEEvent = {
        type: eventType,
        data,
        timestamp: new Date().toISOString(),
      };

      setLastEvent(event);
      const callbacks = callbacksRef.current;
      callbacks.onEvent?.(event);

      // Handle specific event types
      switch (eventType) {
        case 'call.started':
          callbacks.onCallStarted?.(data as CallStartedEvent);
          invalidateCallQueriesForEstablishment(queryClient, establishmentId);
          invalidateDashboardQueriesForEstablishment(queryClient, establishmentId);
          break;

        case 'call.ended':
        case 'call.completed':
        case 'call.failed':
          callbacks.onCallEnded?.(data as CallEndedEvent);
          invalidateCallQueriesForEstablishment(
            queryClient,
            establishmentId,
            (data as { call_id?: string }).call_id
          );
          invalidateDashboardQueriesForEstablishment(queryClient, establishmentId);
          break;

        case 'call.transcript':
        case 'transcript.segment':
          callbacks.onTranscript?.(data as TranscriptEvent);
          invalidateCallQueriesForEstablishment(
            queryClient,
            establishmentId,
            (data as { call_id?: string }).call_id
          );
          break;

        case 'recording.available':
          invalidateCallQueriesForEstablishment(
            queryClient,
            establishmentId,
            (data as { call_id?: string }).call_id
          );
          break;

        case 'runtime.error':
          invalidateCallQueriesForEstablishment(
            queryClient,
            establishmentId,
            (data as { call_id?: string }).call_id
          );
          break;

        case 'call.handoff':
        case 'call.handoff.requested':
        case 'call.handoff.claimed':
        case 'call.handoff.declined':
        case 'call.handoff.cancelled':
        case 'call.handoff.fallback.scheduled':
        case 'call.handoff.fallback.skipped':
        case 'call.handoff.fallback.succeeded':
        case 'call.handoff.fallback.failed':
        case 'call.handoff.fallback.retry':
          invalidateCallQueriesForEstablishment(
            queryClient,
            establishmentId,
            (data as { call_id?: string }).call_id
          );
          break;

        case 'metric.updated':
          const { metric, value } = data as { metric: string; value: unknown };
          callbacks.onMetricUpdated?.(metric, value);
          invalidateDashboardQueriesForEstablishment(queryClient, establishmentId);
          break;

        case 'agent.status_changed':
          invalidateAgentQueriesForEstablishment(queryClient, establishmentId);
          queryClient.invalidateQueries({ queryKey: dashboardKeys.agentUtilization(), exact: true });
          break;
      }
    },
    [establishmentId, queryClient]
  );

  // Connect to SSE
  const connect = useCallback(async () => {
    const attemptId = connectionAttemptRef.current + 1;
    connectionAttemptRef.current = attemptId;

    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }

    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    if (!enabled || config.enableMockData || !establishmentId) {
      setStatus('disconnected');
      return;
    }

    setStatus('connecting');

    const scheduleTicketRetry = () => {
      const retryAttempt = ticketFailureCountRef.current + 1;
      ticketFailureCountRef.current = retryAttempt;

      if (retryAttempt > MAX_TICKET_RETRY_ATTEMPTS) {
        return;
      }

      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
      reconnectTimeoutRef.current = setTimeout(() => {
        reconnectTimeoutRef.current = null;
        if (
          connectionAttemptRef.current === attemptId &&
          enabled &&
          !config.enableMockData &&
          establishmentId
        ) {
          console.log('[SSE] Retrying ticket request...');
          void connect();
        }
      }, getTicketRetryDelay(retryAttempt));
    };

    try {
      const issuedTicket = await requestTicket();
      if (connectionAttemptRef.current !== attemptId) {
        return;
      }
      ticketFailureCountRef.current = 0;

      const eventSource = new EventSource(buildUrl(issuedTicket.ticket));
      eventSourceRef.current = eventSource;

      eventSource.onopen = () => {
        if (connectionAttemptRef.current !== attemptId || eventSourceRef.current !== eventSource) {
          return;
        }
        setStatus('connected');
        reconcileConnectedQueries(queryClient, ticketChannels, establishmentId);
        console.log('[SSE] Connected');
      };

      eventSource.onerror = (error) => {
        if (connectionAttemptRef.current !== attemptId || eventSourceRef.current !== eventSource) {
          return;
        }

        console.error('[SSE] Error:', error);
        setStatus('error');
        eventSource.close();
        eventSourceRef.current = null;

        // Attempt reconnect
        if (reconnectTimeoutRef.current) {
          clearTimeout(reconnectTimeoutRef.current);
        }
        reconnectTimeoutRef.current = setTimeout(() => {
          reconnectTimeoutRef.current = null;
          if (
            connectionAttemptRef.current === attemptId &&
            enabled &&
            !config.enableMockData &&
            establishmentId
          ) {
            console.log('[SSE] Reconnecting...');
            void connect();
          }
        }, config.sseReconnectDelay);
      };

      // Listen for specific event types
      eventSource.addEventListener('connected', () => {
        console.log('[SSE] Handshake complete');
      });

      eventSource.addEventListener('heartbeat', () => {
        // Keep-alive, no action needed
      });

      // Dynamic event listener for all events
      eventSource.onmessage = (event) => {
        if (connectionAttemptRef.current !== attemptId || eventSourceRef.current !== eventSource) return;
        try {
          const data = JSON.parse(event.data);
          handleEvent(data.type || 'message', data.data || data);
        } catch (e) {
          console.warn('[SSE] Failed to parse event:', e);
        }
      };

      // Specific event listeners
      const eventTypes = [
        'call.started',
        'call.ended',
        'call.completed',
        'call.failed',
        'call.transcript',
        'transcript.segment',
        'recording.available',
        'runtime.error',
        'call.handoff',
        'call.handoff.requested',
        'call.handoff.claimed',
        'call.handoff.declined',
        'call.handoff.cancelled',
        'call.handoff.fallback.scheduled',
        'call.handoff.fallback.skipped',
        'call.handoff.fallback.succeeded',
        'call.handoff.fallback.failed',
        'call.handoff.fallback.retry',
        'metric.updated',
        'agent.status_changed',
      ];

      eventTypes.forEach((type) => {
        eventSource.addEventListener(type, (event: MessageEvent) => {
          if (connectionAttemptRef.current !== attemptId || eventSourceRef.current !== eventSource) return;
          try {
            const data = JSON.parse(event.data);
            handleEvent(type, data.data || data);
          } catch (e) {
            console.warn(`[SSE] Failed to parse ${type} event:`, e);
          }
        });
      });
    } catch (error) {
      if (connectionAttemptRef.current !== attemptId) {
        return;
      }
      console.error('[SSE] Failed to connect:', error);
      setStatus('error');
      if (isRetryableTicketError(error)) {
        scheduleTicketRetry();
      }
    }
  }, [buildUrl, enabled, establishmentId, handleEvent, queryClient, requestTicket, ticketChannels]);

  // Reconnect function
  const reconnect = useCallback(() => {
    ticketFailureCountRef.current = 0;
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
    }
    void connect();
  }, [connect]);

  // Connect on mount, disconnect on unmount
  useEffect(() => {
    if (enabled && !config.enableMockData) {
      void connect();
    }

    return () => {
      connectionAttemptRef.current += 1;
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
        eventSourceRef.current = null;
      }
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
        reconnectTimeoutRef.current = null;
      }
      setStatus('disconnected');
    };
  }, [enabled, connect]);

  return {
    status,
    lastEvent,
    reconnect,
  };
}

/**
 * Hook specifically for call transcript streaming
 */
export function useCallTranscriptStream(callId: string, onSegment?: (segment: TranscriptEvent['segment']) => void) {
  const [segments, setSegments] = useState<TranscriptEvent['segment'][]>([]);

  const { status } = useSSE({
    channels: ['calls'],
    enabled: !!callId,
    onTranscript: (event) => {
      if (event.call_id === callId) {
        setSegments((prev) => [...prev, event.segment]);
        onSegment?.(event.segment);
      }
    },
  });

  return {
    status,
    segments,
    clearSegments: () => setSegments([]),
  };
}
