/**
 * API Keys hooks
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiKeysApi } from '../services/apiKeys';
import type { APIKeyCreate } from '../types';

export const apiKeyKeys = {
  all: ['api-keys'] as const,
  list: (establishmentId?: string | null) => [...apiKeyKeys.all, 'list', establishmentId] as const,
  detail: (id: string) => [...apiKeyKeys.all, 'detail', id] as const,
};

/**
 * Hook to list all API keys
 */
export function useAPIKeys(establishmentId?: string | null) {
  return useQuery({
    queryKey: apiKeyKeys.list(establishmentId),
    queryFn: () => apiKeysApi.list(establishmentId as string),
    enabled: Boolean(establishmentId),
  });
}

/**
 * Hook to get single API key
 */
export function useAPIKey(id: string) {
  return useQuery({
    queryKey: apiKeyKeys.detail(id),
    queryFn: () => apiKeysApi.get(id),
    enabled: !!id,
  });
}

/**
 * Hook to create API key
 */
export function useCreateAPIKey(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (data: APIKeyCreate) =>
      apiKeysApi.create({ ...data, establishment_id: establishmentId as string }),
    onSuccess: () => {
      return queryClient.invalidateQueries({ queryKey: apiKeyKeys.all });
    },
  });
}

/**
 * Hook to revoke API key
 */
export function useRevokeAPIKey(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (id: string) => apiKeysApi.revoke(id, establishmentId as string),
    onSuccess: () => {
      return queryClient.invalidateQueries({ queryKey: apiKeyKeys.all });
    },
  });
}

/**
 * Hook to toggle API key status
 */
export function useToggleAPIKey(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ id, isActive }: { id: string; isActive: boolean }) =>
      apiKeysApi.toggle(id, isActive, establishmentId as string),
    onSuccess: () => {
      return queryClient.invalidateQueries({ queryKey: apiKeyKeys.all });
    },
  });
}

/**
 * Hook to rotate API key
 */
export function useRotateAPIKey(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (id: string) => apiKeysApi.rotate(id, establishmentId as string),
    onSuccess: () => {
      return queryClient.invalidateQueries({ queryKey: apiKeyKeys.all });
    },
  });
}
