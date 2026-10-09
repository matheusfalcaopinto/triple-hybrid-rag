/**
 * Campaigns hooks
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEstablishmentId } from '../../contexts';
import { campaignsApi } from '../services/campaigns';
import type { Campaign, CampaignCreate, CampaignUpdate, CampaignStatus } from '../types';

export const campaignKeys = {
  all: ['campaigns'] as const,
  lists: () => [...campaignKeys.all, 'list'] as const,
  list: (status?: CampaignStatus) => [...campaignKeys.lists(), status] as const,
  details: () => [...campaignKeys.all, 'detail'] as const,
  detail: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...campaignKeys.details(), id] as const
      : [...campaignKeys.details(), id, establishmentId] as const,
  stats: (id: string, establishmentId?: string | null) =>
    establishmentId === undefined
      ? [...campaignKeys.details(), id, 'stats'] as const
      : [...campaignKeys.details(), id, 'stats', establishmentId] as const,
};

function assertSelectedEstablishmentCampaign(
  campaign: Campaign,
  establishmentId: string
): Campaign {
  if (campaign.establishment_id !== establishmentId) {
    throw new Error('Campaign does not belong to the selected establishment.');
  }
  return campaign;
}

function invalidateCampaignOperatorState(
  queryClient: ReturnType<typeof useQueryClient>,
  id: string
) {
  queryClient.invalidateQueries({ queryKey: campaignKeys.detail(id) });
  queryClient.invalidateQueries({ queryKey: campaignKeys.lists() });
}

/**
 * Hook to list campaigns
 */
export function useCampaigns(status?: CampaignStatus, establishmentId?: string | null) {
  const selectedEstablishmentId = useEstablishmentId();
  const activeEstablishmentId = establishmentId ?? selectedEstablishmentId;

  return useQuery({
    queryKey: [...campaignKeys.list(status), activeEstablishmentId] as const,
    queryFn: () =>
      campaignsApi.list({ status, establishment_id: activeEstablishmentId as string }),
    enabled: !!activeEstablishmentId,
  });
}

/**
 * Hook to get campaign by ID
 */
export function useCampaign(id: string) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: campaignKeys.detail(id, establishmentId),
    queryFn: async () => {
      const campaign = await campaignsApi.get(id);
      return assertSelectedEstablishmentCampaign(campaign, establishmentId as string);
    },
    enabled: !!id && !!establishmentId,
  });
}

/**
 * Hook to create campaign
 */
export function useCreateCampaign() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (data: CampaignCreate) => campaignsApi.create(data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: campaignKeys.lists() });
    },
  });
}

/**
 * Hook to update campaign
 */
export function useUpdateCampaign() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ id, data }: { id: string; data: CampaignUpdate }) =>
      campaignsApi.update(id, data),
    onSuccess: (_, { id }) => {
      queryClient.invalidateQueries({ queryKey: campaignKeys.detail(id) });
      queryClient.invalidateQueries({ queryKey: campaignKeys.lists() });
    },
  });
}

/**
 * Hook to start campaign
 */
export function useStartCampaign() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (id: string) => campaignsApi.start(id),
    onSuccess: (_, id) => {
      queryClient.invalidateQueries({ queryKey: campaignKeys.detail(id) });
      queryClient.invalidateQueries({ queryKey: campaignKeys.lists() });
    },
  });
}

/**
 * Hook to pause campaign
 */
export function usePauseCampaign() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (id: string) => campaignsApi.pause(id),
    onSuccess: (_, id) => {
      invalidateCampaignOperatorState(queryClient, id);
    },
  });
}

/**
 * Hook to resume campaign
 */
export function useResumeCampaign() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (id: string) => campaignsApi.resume(id),
    onSuccess: (_, id) => {
      invalidateCampaignOperatorState(queryClient, id);
    },
  });
}

/**
 * Hook to cancel campaign
 */
export function useCancelCampaign() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (id: string) => campaignsApi.cancel(id),
    onSuccess: (_, id) => {
      queryClient.invalidateQueries({ queryKey: campaignKeys.detail(id) });
      queryClient.invalidateQueries({ queryKey: campaignKeys.lists() });
    },
  });
}

/**
 * Hook to get campaign stats
 */
export function useCampaignStats(id: string) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: campaignKeys.stats(id, establishmentId),
    queryFn: async () => {
      const campaign = await campaignsApi.get(id);
      assertSelectedEstablishmentCampaign(campaign, establishmentId as string);
      return campaignsApi.getStats(id);
    },
    enabled: !!id && !!establishmentId,
  });
}
