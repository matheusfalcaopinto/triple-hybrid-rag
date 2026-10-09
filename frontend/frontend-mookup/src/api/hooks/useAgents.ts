/**
 * Agents hooks
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { agentsApi } from '../services/agents';
import type { Agent, AgentCreate, AgentUpdate, AgentVersionCreate } from '../types';
import { useEstablishmentId } from '../../contexts/AuthContext';

export const agentKeys = {
  all: ['agents'] as const,
  lists: () => [...agentKeys.all, 'list'] as const,
  list: (establishmentId?: string | null) =>
    [...agentKeys.lists(), establishmentId] as const,
  details: () => [...agentKeys.all, 'detail'] as const,
  detail: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...agentKeys.details(), id] as const
      : [...agentKeys.details(), id, establishmentId] as const,
  versions: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...agentKeys.detail(id), 'versions'] as const
      : [...agentKeys.detail(id), 'versions', establishmentId] as const,
};

function assertSelectedEstablishmentAgent(agent: Agent, establishmentId: string): Agent {
  if (agent.establishment_id !== establishmentId) {
    throw new Error('Agent does not belong to the selected establishment.');
  }
  return agent;
}

/**
 * Hook to list agents
 */
export function useAgents() {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: agentKeys.list(establishmentId),
    queryFn: () => agentsApi.list(establishmentId as string),
    enabled: !!establishmentId,
  });
}

/**
 * Hook to get agent by ID
 */
export function useAgent(id: string) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: agentKeys.detail(id, establishmentId),
    queryFn: async () => {
      const agent = await agentsApi.get(id);
      return assertSelectedEstablishmentAgent(agent, establishmentId as string);
    },
    enabled: !!id && !!establishmentId,
  });
}

/**
 * Hook to create agent
 */
export function useCreateAgent() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (data: AgentCreate) => agentsApi.create(data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: agentKeys.lists() });
    },
  });
}

/**
 * Hook to update agent
 */
export function useUpdateAgent() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ id, data }: { id: string; data: AgentUpdate }) =>
      agentsApi.update(id, data),
    onSuccess: (_, { id }) => {
      queryClient.invalidateQueries({ queryKey: agentKeys.detail(id) });
      queryClient.invalidateQueries({ queryKey: agentKeys.lists() });
    },
  });
}

/**
 * Hook to list agent versions
 */
export function useAgentVersions(agentId: string) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: agentKeys.versions(agentId, establishmentId),
    queryFn: async () => {
      const agent = await agentsApi.get(agentId);
      assertSelectedEstablishmentAgent(agent, establishmentId as string);
      return agentsApi.listVersions(agentId);
    },
    enabled: !!agentId && !!establishmentId,
  });
}

/**
 * Hook to create agent version
 */
export function useCreateAgentVersion() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ agentId, data }: { agentId: string; data: AgentVersionCreate }) =>
      agentsApi.createVersion(agentId, data),
    onSuccess: (_, { agentId }) => {
      queryClient.invalidateQueries({ queryKey: agentKeys.versions(agentId) });
      queryClient.invalidateQueries({ queryKey: agentKeys.detail(agentId) });
    },
  });
}

/**
 * Hook to publish a draft version and make it active
 */
export function usePublishAgentVersion() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ agentId, versionId }: { agentId: string; versionId: string }) =>
      agentsApi.publishVersion(agentId, versionId),
    onSuccess: (_, { agentId }) => {
      queryClient.invalidateQueries({ queryKey: agentKeys.detail(agentId) });
      queryClient.invalidateQueries({ queryKey: agentKeys.versions(agentId) });
    },
  });
}

/**
 * Hook to roll back to a previously published or archived version
 */
export function useRollbackAgentVersion() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ agentId, versionId }: { agentId: string; versionId: string }) =>
      agentsApi.rollbackVersion(agentId, versionId),
    onSuccess: (_, { agentId }) => {
      queryClient.invalidateQueries({ queryKey: agentKeys.detail(agentId) });
      queryClient.invalidateQueries({ queryKey: agentKeys.versions(agentId) });
    },
  });
}
