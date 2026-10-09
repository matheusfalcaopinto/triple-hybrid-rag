/**
 * Leads API service
 */

import { apiClient } from '../client';
import type {
  Lead,
  LeadCreate,
  LeadUpdate,
  LeadStatus,
  LeadImportResult,
  LeadsListResponse,
} from '../types';

export interface LeadFilters {
  status?: LeadStatus;
  source?: string;
  limit?: number;
  offset?: number;
}

function serializeFilters(establishmentId: string, filters?: LeadFilters): Record<string, string | number | boolean | undefined> {
  const activeFilters = filters ?? {};
  const result: Record<string, string | number | boolean | undefined> = {
    establishment_id: establishmentId,
  };
  if (activeFilters.status) result.status = activeFilters.status;
  if (activeFilters.source) result.source = activeFilters.source;
  if (activeFilters.limit !== undefined) result.limit = activeFilters.limit;
  if (activeFilters.offset !== undefined) result.offset = activeFilters.offset;
  return result;
}

export const leadsApi = {
  /**
   * List leads with filters
   */
  list: async (establishmentId: string, params?: LeadFilters): Promise<LeadsListResponse> => {
    return apiClient.get<LeadsListResponse>('/leads', {
      params: serializeFilters(establishmentId, params),
    });
  },

  /**
   * Create new lead
   */
  create: async (establishmentId: string, data: LeadCreate): Promise<Lead> => {
    return apiClient.post<Lead>('/leads', data, {
      params: { establishment_id: establishmentId },
    });
  },

  /**
   * Update lead
   */
  update: async (id: string, data: LeadUpdate): Promise<Lead> => {
    return apiClient.patch<Lead>(`/leads/${id}`, data);
  },

  /**
   * Update lead status
   */
  updateStatus: async (id: string, status: LeadStatus): Promise<Lead> => {
    return apiClient.patch<Lead>(`/leads/${id}`, { status });
  },

  importCsv: async (establishmentId: string, file: File): Promise<LeadImportResult> => {
    const formData = new FormData();
    formData.append('file', file);
    return apiClient.upload<LeadImportResult>('/leads/import', formData, {
      params: { establishment_id: establishmentId },
    });
  },
};
