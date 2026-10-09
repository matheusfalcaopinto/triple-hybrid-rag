/**
 * Calls API service
 */

import { apiClient } from '../client';
import { API_URL } from '../../config';
import type {
  Call,
  CallWithDetails,
  CallTranscriptSegment,
  CallRecording,
  CallFilters,
  PaginatedResponse,
} from '../types';

interface BackendSentiment {
  label?: 'positive' | 'neutral' | 'negative' | null;
  score?: number | null;
  computed_at?: string | null;
}

interface BackendCallResponse {
  call_id: string;
  product_call_id?: string | null;
  engine_call_id?: string | null;
  provider: string;
  channel?: string | null;
  provider_call_sid?: string | null;
  establishment_id: string;
  agent_id?: string | null;
  agent_version_id?: string | null;
  status: string;
  direction: 'inbound' | 'outbound';
  from_e164: string;
  to_e164: string;
  started_at?: string | null;
  answered_at?: string | null;
  ended_at?: string | null;
  duration_seconds?: number | null;
  sentiment?: BackendSentiment | null;
  artifacts?: {
    transcript?: string | null;
    recording?: string | null;
    post_call?: string | null;
  } | null;
  hangup_by?: string | null;
  final_status?: string | null;
}

interface BackendCallsListResponse {
  items: BackendCallResponse[];
  total?: number | null;
  cursor?: string | null;
}

interface BackendTranscriptSegment {
  segment_id: string;
  speaker: 'agent' | 'caller' | 'customer' | 'system';
  text: string;
  started_at: string;
  ended_at: string;
  confidence?: number | null;
}

interface BackendTranscriptResponse {
  call_id: string;
  items: BackendTranscriptSegment[];
  cursor?: string | null;
  is_complete: boolean;
}

interface BackendRecordingResponse {
  call_id: string;
  status?: string | null;
  recording_url?: string | null;
  content_type?: string | null;
  duration_seconds?: number | null;
  file_size_bytes?: number | null;
}

export interface HandoffQueueItem {
  handoff_id: string;
  call_id: string;
  establishment_id: string;
  status: string;
  mode: string;
  fallback_mode: string;
  reason?: string | null;
  handoff_e164?: string | null;
  requested_by_user_id?: string | null;
  assigned_operator_user_id?: string | null;
  media_session_id?: string | null;
  signaling_url?: string | null;
  created_at: string;
  expires_at: string;
  claimed_at?: string | null;
  trace_id: string;
}

export interface HandoffQueueResponse {
  items: HandoffQueueItem[];
}

export interface OperatorSessionResponse {
  operator_session_id: string;
  establishment_id: string;
  user_id: string;
  status: string;
  display_name?: string | null;
  current_handoff_id?: string | null;
  last_seen_at: string;
}

export interface CallHandoffResponse {
  call_id: string;
  handoff_id: string;
  status: string;
  mode: string;
  fallback_mode: string;
  handoff_e164?: string | null;
  media_session_id?: string | null;
  media_ticket?: string | null;
  media_ticket_expires_at?: string | null;
  turn?: Record<string, unknown> | null;
  signaling_url?: string | null;
  expires_at: string;
  trace_id: string;
}

// Helper to serialize filters to query params
function serializeFilters(
  filters?: CallFilters & { page?: number; page_size?: number }
): Record<string, string | number | boolean | undefined> | undefined {
  if (!filters) return undefined;
  const result: Record<string, string | number | boolean | undefined> = {};
  if (filters.establishment_id) result.establishment_id = filters.establishment_id;
  if (filters.status) result.status = filters.status;
  if (filters.direction) result.direction = filters.direction;
  if (filters.agent_id) result.agent_id = filters.agent_id;
  if (filters.date_from) result.from_date = filters.date_from;
  if (filters.date_to) result.to_date = filters.date_to;
  if (filters.page_size !== undefined) result.limit = filters.page_size;
  if (filters.page !== undefined && filters.page_size !== undefined) {
    result.offset = Math.max(0, filters.page - 1) * filters.page_size;
  }
  return result;
}

function normalizeCall(call: BackendCallResponse): CallWithDetails {
  const startedAt = call.started_at ?? undefined;
  const sentimentScore = call.sentiment?.score ?? undefined;
  const sentimentLabel = call.sentiment?.label ?? undefined;

  return {
    id: call.call_id,
    call_id: call.call_id,
    product_call_id: call.product_call_id ?? undefined,
    engine_call_id: call.engine_call_id ?? undefined,
    provider: call.provider,
    channel: call.channel ?? 'pstn',
    provider_call_sid: call.provider_call_sid ?? undefined,
    establishment_id: call.establishment_id,
    agent_id: call.agent_id ?? undefined,
    agent_version_id: call.agent_version_id ?? undefined,
    direction: call.direction,
    status: call.status as Call['status'],
    from_number: call.from_e164,
    to_number: call.to_e164,
    from_e164: call.from_e164,
    to_e164: call.to_e164,
    started_at: startedAt,
    answered_at: call.answered_at ?? undefined,
    ended_at: call.ended_at ?? undefined,
    duration_seconds: call.duration_seconds ?? undefined,
    cost: undefined,
    sentiment_score: sentimentScore,
    sentiment_label: sentimentLabel,
    artifacts: {
      transcript: call.artifacts?.transcript ?? 'pending',
      recording: call.artifacts?.recording ?? 'pending',
      post_call: call.artifacts?.post_call ?? 'pending',
    },
    outcome: call.final_status ?? undefined,
    metadata: {},
    created_at: startedAt ?? call.answered_at ?? call.ended_at ?? undefined,
    updated_at: call.ended_at ?? call.answered_at ?? startedAt ?? undefined,
    transcript_count: 0,
    has_recording: call.artifacts?.recording === 'available',
  };
}

function normalizeTranscriptSegment(
  callId: string,
  segment: BackendTranscriptSegment,
  firstStartedAtMs: number
): CallTranscriptSegment {
  const startedAtMs = new Date(segment.started_at).getTime();
  const endedAtMs = new Date(segment.ended_at).getTime();

  return {
    id: segment.segment_id,
    segment_id: segment.segment_id,
    call_id: callId,
    speaker: segment.speaker === 'customer' ? 'caller' : segment.speaker,
    text: segment.text,
    start_time: firstStartedAtMs ? Math.max(0, (startedAtMs - firstStartedAtMs) / 1000) : 0,
    end_time: firstStartedAtMs ? Math.max(0, (endedAtMs - firstStartedAtMs) / 1000) : 0,
    started_at: segment.started_at,
    ended_at: segment.ended_at,
    confidence: segment.confidence ?? undefined,
    created_at: segment.started_at,
  };
}

export const callsApi = {
  /**
   * List calls with filters
   */
  list: async (
    params?: CallFilters & { page?: number; page_size?: number }
  ): Promise<PaginatedResponse<CallWithDetails>> => {
    const page = params?.page ?? 1;
    const pageSize = params?.page_size ?? 50;
    const response = await apiClient.get<BackendCallsListResponse>('/calls', {
      params: serializeFilters({ ...params, page, page_size: pageSize }),
    });
    const total = response.total ?? response.items.length;

    return {
      items: response.items.map(normalizeCall),
      total,
      page,
      page_size: pageSize,
      pages: Math.max(1, Math.ceil(total / pageSize)),
    };
  },

  /**
   * Get call by ID
   */
  get: async (id: string): Promise<CallWithDetails> => {
    return normalizeCall(await apiClient.get<BackendCallResponse>(`/calls/${id}`));
  },

  /**
   * Get call transcript
   */
  getTranscript: async (id: string): Promise<CallTranscriptSegment[]> => {
    const items: BackendTranscriptSegment[] = [];
    let cursor: string | null | undefined;
    let isComplete = false;

    while (!isComplete) {
      const response = await apiClient.get<BackendTranscriptResponse>(`/calls/${id}/transcript`, {
        params: cursor ? { cursor, limit: 500 } : { limit: 500 },
      });
      items.push(...response.items);
      cursor = response.cursor;
      isComplete = response.is_complete || !cursor;
    }

    const firstStartedAtMs = items[0]?.started_at
      ? new Date(items[0].started_at).getTime()
      : 0;
    return items.map((segment) =>
      normalizeTranscriptSegment(id, segment, firstStartedAtMs)
    );
  },

  /**
   * Get call recording
   */
  getRecording: async (id: string): Promise<CallRecording | null> => {
    const recording = await apiClient.get<BackendRecordingResponse>(`/calls/${id}/recording`);
    if (recording.status !== 'available' || !recording.recording_url) {
      return null;
    }
    return {
      id: `recording:${recording.call_id}`,
      call_id: recording.call_id,
      url: recording.recording_url,
      recording_url: recording.recording_url,
      status: recording.status,
      content_type: recording.content_type ?? undefined,
      duration_seconds: recording.duration_seconds ?? undefined,
      format: recording.content_type ?? undefined,
      size_bytes: recording.file_size_bytes ?? undefined,
    };
  },

  /**
   * Download authenticated recording content through the control-plane proxy.
   */
  getRecordingContent: async (id: string): Promise<Blob> => {
    return apiClient.getBlob(`/calls/${id}/recording/content`);
  },

  listHandoffs: async (establishmentId: string): Promise<HandoffQueueResponse> => {
    return apiClient.get<HandoffQueueResponse>('/calls/handoffs/queue', {
      params: { establishment_id: establishmentId },
    });
  },

  createOperatorSession: async (
    establishmentId: string,
    data: { status: 'available' | 'busy' | 'offline'; display_name?: string }
  ): Promise<OperatorSessionResponse> => {
    return apiClient.post<OperatorSessionResponse>('/calls/handoffs/operator-session', data, {
      params: { establishment_id: establishmentId },
    });
  },

  claimHandoff: async (
    handoffId: string,
    data: { operator_session_id?: string | null } = {}
  ): Promise<CallHandoffResponse> => {
    return apiClient.post<CallHandoffResponse>(`/calls/handoffs/${handoffId}/claim`, data);
  },

  renewHandoffMediaTicket: async (handoffId: string): Promise<CallHandoffResponse> => {
    return apiClient.post<CallHandoffResponse>(`/calls/handoffs/${handoffId}/media-ticket`);
  },

  declineHandoff: async (handoffId: string, reason?: string): Promise<HandoffQueueItem> => {
    return apiClient.post<HandoffQueueItem>(`/calls/handoffs/${handoffId}/decline`, {
      reason: reason || undefined,
    });
  },

  cancelHandoff: async (handoffId: string): Promise<HandoffQueueItem> => {
    return apiClient.post<HandoffQueueItem>(`/calls/handoffs/${handoffId}/cancel`);
  },
};

export function buildTicketWebSocketUrl(signalingUrl?: string | null, ticket?: string | null): string | null {
  if (!signalingUrl || !ticket) return null;
  const base = new URL(API_URL);
  const url = new URL(signalingUrl, base.origin);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.searchParams.set('ticket', ticket);
  return url.toString();
}
