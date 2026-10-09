/**
 * Calls hooks
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEstablishmentId } from '../../contexts';
import { ApiError, AuthError } from '../client';
import { callsApi } from '../services/calls';
import type { CallFilters, CallWithDetails } from '../types';

const HANDOFF_QUEUE_REFETCH_INTERVAL_MS = 5_000;
const HANDOFF_QUEUE_MAX_RETRY_ATTEMPTS = 3;
const HANDOFF_QUEUE_MAX_RETRY_DELAY_MS = 10_000;

export const callKeys = {
  all: ['calls'] as const,
  lists: () => [...callKeys.all, 'list'] as const,
  list: (filters?: CallFilters) => [...callKeys.lists(), filters] as const,
  details: () => [...callKeys.all, 'detail'] as const,
  detail: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...callKeys.details(), id] as const
      : [...callKeys.details(), id, establishmentId] as const,
  transcript: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...callKeys.details(), id, 'transcript'] as const
      : [...callKeys.details(), id, 'transcript', establishmentId] as const,
  recording: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...callKeys.details(), id, 'recording'] as const
      : [...callKeys.details(), id, 'recording', establishmentId] as const,
  handoffs: (establishmentId?: string | null) =>
    [...callKeys.all, 'handoffs', establishmentId] as const,
};

function assertSelectedEstablishmentCall(call: CallWithDetails, establishmentId: string): CallWithDetails {
  if (call.establishment_id !== establishmentId) {
    throw new Error('Call does not belong to the selected establishment.');
  }
  return call;
}

function isPermanentHandoffQueueError(error: unknown) {
  if (error instanceof AuthError) {
    return true;
  }
  if (error instanceof ApiError) {
    return [401, 403, 404, 422].includes(error.status);
  }
  return false;
}

/**
 * Hook to list calls
 */
export function useCalls(filters?: CallFilters & { page?: number; page_size?: number }, enabled = true) {
  const establishmentId = useEstablishmentId();
  const mergedFilters = establishmentId
    ? { ...filters, establishment_id: filters?.establishment_id ?? establishmentId }
    : filters;

  return useQuery({
    queryKey: callKeys.list(mergedFilters),
    queryFn: () => callsApi.list(mergedFilters),
    enabled: enabled && Boolean(mergedFilters?.establishment_id),
  });
}

/**
 * Hook to get call by ID
 */
export function useCall(id: string) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: callKeys.detail(id, establishmentId),
    queryFn: async () => {
      const call = await callsApi.get(id);
      return assertSelectedEstablishmentCall(call, establishmentId as string);
    },
    enabled: !!id && !!establishmentId,
  });
}

/**
 * Hook to get call transcript
 */
export function useCallTranscript(id: string) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: callKeys.transcript(id, establishmentId),
    queryFn: async () => {
      const call = await callsApi.get(id);
      assertSelectedEstablishmentCall(call, establishmentId as string);
      return callsApi.getTranscript(id);
    },
    enabled: !!id && !!establishmentId,
  });
}

/**
 * Hook to get call recording
 */
export function useCallRecording(id: string, enabled = true) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: callKeys.recording(id, establishmentId),
    queryFn: async () => {
      const call = await callsApi.get(id);
      assertSelectedEstablishmentCall(call, establishmentId as string);
      return callsApi.getRecording(id);
    },
    enabled: enabled && !!id && !!establishmentId,
    retry: false,
  });
}

export function useHandoffQueue(establishmentId?: string | null) {
  return useQuery({
    queryKey: callKeys.handoffs(establishmentId),
    queryFn: () => callsApi.listHandoffs(establishmentId as string),
    enabled: Boolean(establishmentId),
    refetchInterval: (query) =>
      isPermanentHandoffQueueError(query.state.error)
        ? false
        : HANDOFF_QUEUE_REFETCH_INTERVAL_MS,
    refetchIntervalInBackground: true,
    retry: (failureCount, error) =>
      !isPermanentHandoffQueueError(error) && failureCount < HANDOFF_QUEUE_MAX_RETRY_ATTEMPTS,
    retryDelay: (attempt) =>
      Math.min(1_000 * 2 ** attempt, HANDOFF_QUEUE_MAX_RETRY_DELAY_MS),
  });
}

export function useCreateOperatorSession(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (data: { status: 'available' | 'busy' | 'offline'; display_name?: string }) =>
      callsApi.createOperatorSession(establishmentId as string, data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: callKeys.handoffs(establishmentId) });
    },
  });
}

export function useClaimHandoff(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (data: { handoffId: string; operator_session_id?: string | null }) =>
      callsApi.claimHandoff(data.handoffId, { operator_session_id: data.operator_session_id }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: callKeys.handoffs(establishmentId) });
    },
  });
}

export function useRenewHandoffMediaTicket(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (handoffId: string) => callsApi.renewHandoffMediaTicket(handoffId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: callKeys.handoffs(establishmentId) });
    },
  });
}

export function useDeclineHandoff(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (data: { handoffId: string; reason?: string }) =>
      callsApi.declineHandoff(data.handoffId, data.reason),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: callKeys.handoffs(establishmentId) });
    },
  });
}

export function useCancelHandoff(establishmentId?: string | null) {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (handoffId: string) => callsApi.cancelHandoff(handoffId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: callKeys.handoffs(establishmentId) });
    },
  });
}
