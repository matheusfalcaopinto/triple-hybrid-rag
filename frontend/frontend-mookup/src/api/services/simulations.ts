import { API_URL } from '../../config';
import { apiClient } from '../client';

export interface SimulationCreateRequest {
  client_request_key: string;
  provider_mode?: 'fake' | 'live';
  allow_live_provider?: boolean;
  metadata?: Record<string, unknown>;
}

export interface SimulationResponse {
  simulation_id: string;
  establishment_id: string;
  agent_id: string;
  agent_version_id: string;
  call_id: string;
  engine_simulation_id?: string | null;
  provider_mode: string;
  status: string;
  created_at: string;
  operation_status?: 'pending' | 'succeeded' | 'failed' | 'uncertain';
  execution_state?: 'ready' | 'blocked' | 'unavailable' | 'legacy';
  can_submit?: boolean;
  status_url?: string | null;
  history_url?: string | null;
  pinned_version?: string | null;
  error_code?: string | null;
  reserved_at?: string | null;
  deadline_at?: string | null;
  finished_at?: string | null;
}

export interface SimulationToolInvocation {
  tool_name: string;
  arguments?: Record<string, unknown>;
  invocation_id: string;
  schema_hash?: string | null;
}

export interface SimulationToolResult {
  tool_name: string;
  outcome: string;
  result?: Record<string, unknown> | null;
  error?: string | null;
  audit_id: string | null;
}

export interface SimulationTurnResponse {
  turn_id: string;
  simulation_id: string;
  input_text?: string | null;
  engine_turn_id?: string | null;
  response_text?: string | null;
  tool_results: SimulationToolResult[];
  trace_id: string;
  created_at: string;
  operation_status?: 'pending' | 'succeeded' | 'failed' | 'uncertain';
  execution_state?: 'ready' | 'blocked' | 'unavailable' | 'legacy';
  can_submit?: boolean;
  status_url?: string | null;
  history_url?: string | null;
  sequence?: number | null;
  redacted_tool_outcomes?: SimulationToolResult[];
  error_code?: string | null;
  reserved_at?: string | null;
  deadline_at?: string | null;
  finished_at?: string | null;
}

export interface SimulationTurnHistoryResponse {
  items: SimulationTurnResponse[];
  next_cursor?: string | null;
}

export interface SimulationVoiceTicketResponse {
  simulation_id: string;
  ticket: string;
  expires_at: string;
  signaling_url: string;
  turn?: Record<string, unknown> | null;
  media_session_id?: string | null;
}

export const simulationsApi = {
  create: async (
    agentId: string,
    data: SimulationCreateRequest
  ): Promise<SimulationResponse> => {
    return apiClient.post<SimulationResponse>(`/agents/${agentId}/simulations`, {
      provider_mode: data.provider_mode ?? 'fake',
      allow_live_provider: false,
      client_request_key: data.client_request_key,
      metadata: data.metadata,
    });
  },

  findByRequestKey: async (
    agentId: string,
    clientRequestKey: string
  ): Promise<SimulationResponse> => {
    return apiClient.get<SimulationResponse>(
      `/agents/${agentId}/simulation-requests/${clientRequestKey}`
    );
  },

  get: async (agentId: string, simulationId: string): Promise<SimulationResponse> => {
    return apiClient.get<SimulationResponse>(`/agents/${agentId}/simulations/${simulationId}`);
  },

  createTurn: async (
    simulationId: string,
    data: { client_turn_key: string; message: string; tool_invocations?: SimulationToolInvocation[] }
  ): Promise<SimulationTurnResponse> => {
    return apiClient.post<SimulationTurnResponse>(`/simulations/${simulationId}/turns`, {
      client_turn_key: data.client_turn_key,
      message: data.message,
      tool_invocations: data.tool_invocations ?? [],
    });
  },

  findTurnByRequestKey: async (
    simulationId: string,
    clientTurnKey: string
  ): Promise<SimulationTurnResponse> => {
    return apiClient.get<SimulationTurnResponse>(
      `/simulations/${simulationId}/turn-requests/${clientTurnKey}`
    );
  },

  history: async (
    agentId: string,
    simulationId: string,
    params: { limit?: number; cursor?: string } = {}
  ): Promise<SimulationTurnHistoryResponse> => {
    return apiClient.get<SimulationTurnHistoryResponse>(
      `/agents/${agentId}/simulations/${simulationId}/turns`,
      { params }
    );
  },

  createVoiceTicket: async (simulationId: string): Promise<SimulationVoiceTicketResponse> => {
    return apiClient.post<SimulationVoiceTicketResponse>(`/simulations/${simulationId}/voice-ticket`);
  },
};

export function buildSimulationVoiceWebSocketUrl(
  signalingUrl?: string | null,
  ticket?: string | null
): string | null {
  if (!signalingUrl || !ticket) return null;
  const base = new URL(API_URL);
  const url = new URL(signalingUrl, base.origin);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.searchParams.set('ticket', ticket);
  return url.toString();
}
