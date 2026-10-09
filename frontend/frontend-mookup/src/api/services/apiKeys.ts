import { apiClient } from '../client';
import type {
  APIKey,
  APIKeyCreate,
  APIKeyCreated,
  MessageResponse,
} from '../types';

export const apiKeysApi = {
  /**
   * List all API keys
   */
  list: async (establishmentId: string): Promise<APIKey[]> => {
    return apiClient.get<APIKey[]>('/api-keys', {
      params: { establishment_id: establishmentId },
    });
  },

  /**
   * Get single API key
   */
  get: async (id: string): Promise<APIKey> => {
    return apiClient.get<APIKey>(`/api-keys/${id}`);
  },

  /**
   * Create new API key
   */
  create: async (data: APIKeyCreate & { establishment_id: string }): Promise<APIKeyCreated> => {
    return apiClient.post<APIKeyCreated>('/api-keys', data, {
      params: { establishment_id: data.establishment_id },
    });
  },

  /**
   * Revoke/delete API key
   */
  revoke: async (id: string, establishmentId: string): Promise<MessageResponse> => {
    return apiClient.delete<MessageResponse>(`/api-keys/${id}`, {
      params: { establishment_id: establishmentId },
    });
  },

  /**
   * Toggle API key active status
   */
  toggle: async (id: string, isActive: boolean, establishmentId: string): Promise<APIKey> => {
    return apiClient.patch<APIKey>(
      `/api-keys/${id}`,
      { is_active: isActive, establishment_id: establishmentId },
      { params: { establishment_id: establishmentId } }
    );
  },

  /**
   * Rotate API key (regenerate with same settings)
   */
  rotate: async (id: string, establishmentId: string): Promise<APIKeyCreated> => {
    return apiClient.post<APIKeyCreated>(
      `/api-keys/${id}/rotate`,
      { establishment_id: establishmentId },
      { params: { establishment_id: establishmentId } }
    );
  },
};
