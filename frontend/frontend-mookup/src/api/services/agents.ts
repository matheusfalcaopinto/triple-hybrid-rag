/**
 * Agents API service
 */

import { apiClient } from '../client';
import type {
  Agent,
  AgentCreate,
  AgentUpdate,
  AgentVersion,
  AgentVersionCreate,
  AgentVersionPublishResult,
  AgentsListResponse,
} from '../types';

export const agentsApi = {
  /**
   * List all agents for current establishment
   */
  list: async (establishmentId: string): Promise<AgentsListResponse> => {
    return apiClient.get<AgentsListResponse>(
      `/establishments/${establishmentId}/agents`
    );
  },

  /**
   * Get agent by ID
   */
  get: async (id: string): Promise<Agent> => {
    return apiClient.get<Agent>(`/agents/${id}`);
  },

  /**
   * Create new agent
   */
  create: async (data: AgentCreate): Promise<Agent> => {
    if (!data.establishment_id) {
      throw new Error('establishment_id is required to create an agent');
    }
    return apiClient.post<Agent>(`/establishments/${data.establishment_id}/agents`, data);
  },

  /**
   * Update agent
   */
  update: async (id: string, data: AgentUpdate): Promise<Agent> => {
    return apiClient.patch<Agent>(`/agents/${id}`, data);
  },

  // ============ Versions ============

  /**
   * List agent versions
   */
  listVersions: async (agentId: string): Promise<AgentVersion[]> => {
    return apiClient.get<AgentVersion[]>(`/agents/${agentId}/versions`);
  },

  /**
   * Create new version
   */
  createVersion: async (agentId: string, data: AgentVersionCreate): Promise<AgentVersion> => {
    return apiClient.post<AgentVersion>(`/agents/${agentId}/versions`, data);
  },

  /**
   * Publish a draft version and make it active
   */
  publishVersion: async (agentId: string, versionId: string): Promise<AgentVersionPublishResult> => {
    return apiClient.post<AgentVersionPublishResult>(`/agents/${agentId}/versions/${versionId}/publish`);
  },

  /**
   * Roll back to a previously published or archived version
   */
  rollbackVersion: async (agentId: string, versionId: string): Promise<AgentVersionPublishResult> => {
    return apiClient.post<AgentVersionPublishResult>(`/agents/${agentId}/versions/${versionId}/rollback`);
  },
};
