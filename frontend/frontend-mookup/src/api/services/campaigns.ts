/**
 * Campaigns API service
 */

import { apiClient } from '../client';
import type {
  Campaign,
  CampaignCreate,
  CampaignUpdate,
  CampaignStatus,
  CampaignStats,
  PaginatedResponse,
  MessageResponse,
} from '../types';

export interface CampaignEnrollment {
  id: string;
  campaign_id: string;
  lead_id: string;
  lead_name?: string;
  lead_phone: string;
  status: 'pending' | 'calling' | 'completed' | 'failed' | 'skipped';
  call_id?: string;
  attempted_at?: string;
  completed_at?: string;
}

export interface CampaignRun {
  id: string;
  campaign_id: string;
  status: 'running' | 'paused' | 'completed' | 'cancelled';
  started_at: string;
  ended_at?: string;
  leads_processed: number;
  leads_connected: number;
}

export const campaignsApi = {
  /**
   * List campaigns
   */
  list: async (params?: {
    establishment_id?: string;
    status?: CampaignStatus;
    page?: number;
    page_size?: number;
  }): Promise<PaginatedResponse<Campaign>> => {
    const page = params?.page ?? 1;
    const pageSize = params?.page_size ?? 50;
    const response = await apiClient.get<Partial<PaginatedResponse<Campaign>> & { items: Campaign[] }>(
      '/campaigns',
      { params }
    );
    const total = response.total ?? response.items.length;
    return {
      items: response.items,
      total,
      page: response.page ?? page,
      page_size: response.page_size ?? pageSize,
      pages: response.pages ?? Math.max(1, Math.ceil(total / pageSize)),
    };
  },

  /**
   * Get campaign by ID
   */
  get: async (id: string): Promise<Campaign> => {
    return apiClient.get<Campaign>(`/campaigns/${id}`);
  },

  /**
   * Create new campaign
   */
  create: async (data: CampaignCreate): Promise<Campaign> => {
    const establishmentId = (data as CampaignCreate & { establishment_id?: string }).establishment_id;
    const payload = { ...data };
    delete (payload as CampaignCreate & { establishment_id?: string }).establishment_id;
    return apiClient.post<Campaign>('/campaigns', payload, {
      params: establishmentId ? { establishment_id: establishmentId } : undefined,
    });
  },

  /**
   * Update campaign
   */
  update: async (id: string, data: CampaignUpdate): Promise<Campaign> => {
    return apiClient.patch<Campaign>(`/campaigns/${id}`, data);
  },

  /**
   * Delete campaign
   */
  delete: async (id: string): Promise<MessageResponse> => {
    return apiClient.delete<MessageResponse>(`/campaigns/${id}`);
  },

  // ============ Campaign Actions ============

  /**
   * Start campaign
   */
  start: async (id: string): Promise<Campaign> => {
    return apiClient.post<Campaign>(`/campaigns/${id}/start`);
  },

  /**
   * Pause campaign
   */
  pause: async (id: string): Promise<Campaign> => {
    return apiClient.post<Campaign>(`/campaigns/${id}/pause`);
  },

  /**
   * Resume campaign
   */
  resume: async (id: string): Promise<Campaign> => {
    return apiClient.post<Campaign>(`/campaigns/${id}/resume`);
  },

  /**
   * Cancel campaign
   */
  cancel: async (id: string): Promise<Campaign> => {
    return apiClient.post<Campaign>(`/campaigns/${id}/cancel`);
  },

  getStats: async (id: string): Promise<CampaignStats> => {
    const campaign = await campaignsApi.get(id);
    const total = campaign.total_leads || 0;
    return {
      total_leads: total,
      leads_contacted: campaign.leads_contacted || 0,
      leads_completed: campaign.leads_completed || 0,
      success_rate: total ? (campaign.leads_completed || 0) / total : 0,
    };
  },
};
