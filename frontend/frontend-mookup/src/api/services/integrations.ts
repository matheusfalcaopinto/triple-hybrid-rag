/**
 * Integrations API service
 */

import { apiClient } from '../client';
import type {
  Integration,
  IntegrationConnection,
  IntegrationConnectionCreate,
  MessageResponse,
} from '../types';

export interface OAuthStartResponse {
  auth_url: string;
  state: string;
}

export interface ToolProxyRequest {
  tool_name: string;
  parameters: Record<string, unknown>;
}

export interface ToolProxyResponse {
  success: boolean;
  result?: unknown;
  error?: string;
}

export interface IntegrationConnectResponse {
  integration_id: string;
  type: string;
  status: string;
  auth_url?: string | null;
}

export const integrationsApi = {
  /**
   * List available integrations
   */
  listAvailable: async (): Promise<Integration[]> => {
    return apiClient.get<Integration[]>('/integrations');
  },

  /**
   * Get integration details
   */
  get: async (id: string): Promise<Integration> => {
    return apiClient.get<Integration>(`/integrations/${id}`);
  },

  // ============ Connections ============

  /**
   * List connected integrations for establishment
   */
  listConnections: async (establishmentId: string): Promise<IntegrationConnection[]> => {
    return apiClient.get<IntegrationConnection[]>(
      `/establishments/${establishmentId}/integrations`
    );
  },

  /**
   * Get connection details
   */
  getConnection: async (id: string): Promise<IntegrationConnection> => {
    return apiClient.get<IntegrationConnection>(`/integrations/${id}`);
  },

  /**
   * Create connection (for non-OAuth integrations)
   */
  createConnection: async (
    establishmentId: string,
    data: IntegrationConnectionCreate
  ): Promise<IntegrationConnectResponse> => {
    return apiClient.post<IntegrationConnectResponse>(
      `/establishments/${establishmentId}/integrations`,
      data
    );
  },

  /**
   * Update connection config
   */
  updateConnection: async (
    id: string,
    config: Record<string, unknown>
  ): Promise<IntegrationConnection> => {
    return apiClient.patch<IntegrationConnection>(`/integrations/${id}`, { config });
  },

  /**
   * Delete connection
   */
  deleteConnection: async (id: string): Promise<MessageResponse> => {
    throw new Error('Integration disconnect is not available in the current backend contract');
  },

  /**
   * Toggle connection active state
   */
  toggleConnection: async (id: string, isActive: boolean): Promise<IntegrationConnection> => {
    return apiClient.patch<IntegrationConnection>(`/integrations/${id}`, {
      is_enabled: isActive,
    });
  },

  // ============ OAuth ============

  /**
   * Start OAuth flow
   */
  startOAuth: async (integrationId: string): Promise<OAuthStartResponse> => {
    throw new Error(`OAuth is not available for integration ${integrationId}`);
  },

  /**
   * Complete OAuth flow (handle callback)
   */
  completeOAuth: async (
    integrationId: string,
    code: string,
    state: string
  ): Promise<IntegrationConnection> => {
    throw new Error(`OAuth callback is not available for integration ${integrationId}`);
  },

  // ============ Sync ============

  /**
   * Trigger sync for connection
   */
  syncConnection: async (id: string): Promise<MessageResponse> => {
    throw new Error('Integration sync is not available in the current backend contract');
  },

  /**
   * Get sync status
   */
  getSyncStatus: async (id: string): Promise<{
    status: 'syncing' | 'synced' | 'error';
    last_sync_at?: string;
    error?: string;
  }> => {
    throw new Error('Integration sync status is not available in the current backend contract');
  },

  // ============ Tool Proxy ============

  /**
   * Execute tool through integration
   */
  executeTool: async (
    connectionId: string,
    request: ToolProxyRequest
  ): Promise<ToolProxyResponse> => {
    throw new Error(`Integration tool execution is not available for connection ${connectionId}`);
  },
};
