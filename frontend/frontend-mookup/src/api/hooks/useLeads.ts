/**
 * Leads hooks
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { leadsApi, type LeadFilters } from '../services/leads';
import type { LeadCreate, LeadUpdate, LeadStatus } from '../types';
import { useEstablishmentId } from '../../contexts/AuthContext';

export const leadKeys = {
  all: ['leads'] as const,
  lists: () => [...leadKeys.all, 'list'] as const,
  list: (establishmentId?: string | null, filters?: LeadFilters) =>
    [...leadKeys.lists(), establishmentId, filters] as const,
  details: () => [...leadKeys.all, 'detail'] as const,
  detail: (id: string) => [...leadKeys.details(), id] as const,
};

/**
 * Hook to list leads
 */
export function useLeads(filters?: LeadFilters) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: leadKeys.list(establishmentId, filters),
    queryFn: () => leadsApi.list(establishmentId as string, filters),
    enabled: !!establishmentId,
  });
}

/**
 * Hook to create lead
 */
export function useCreateLead() {
  const queryClient = useQueryClient();
  const establishmentId = useEstablishmentId();

  return useMutation({
    mutationFn: (data: LeadCreate) => {
      if (!establishmentId) {
        throw new Error('Select an establishment before creating a lead.');
      }
      return leadsApi.create(establishmentId, data);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: leadKeys.lists() });
    },
  });
}

/**
 * Hook to update lead
 */
export function useUpdateLead() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ id, data }: { id: string; data: LeadUpdate }) =>
      leadsApi.update(id, data),
    onSuccess: (_, { id }) => {
      queryClient.invalidateQueries({ queryKey: leadKeys.detail(id) });
      queryClient.invalidateQueries({ queryKey: leadKeys.lists() });
    },
  });
}

/**
 * Hook to update lead status
 */
export function useUpdateLeadStatus() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ id, status }: { id: string; status: LeadStatus }) =>
      leadsApi.updateStatus(id, status),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: leadKeys.lists() });
    },
  });
}

/**
 * Hook to import leads from CSV
 */
export function useImportLeads() {
  const queryClient = useQueryClient();
  const establishmentId = useEstablishmentId();

  return useMutation({
    mutationFn: (file: File) => {
      if (!establishmentId) {
        throw new Error('Select an establishment before importing leads.');
      }
      return leadsApi.importCsv(establishmentId, file);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: leadKeys.lists() });
    },
  });
}
