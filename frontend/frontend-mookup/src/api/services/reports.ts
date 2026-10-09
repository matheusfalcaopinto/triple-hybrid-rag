import { apiClient } from '../client';
import type { OperationalReport, ReportFilters } from '../types';

function reportParams(filters: ReportFilters): Record<string, string | number | undefined> {
  return {
    establishment_id: filters.establishment_id,
    days: filters.days,
    limit: filters.limit,
  };
}

export const reportsApi = {
  getOperational: async (filters: ReportFilters): Promise<OperationalReport> => {
    return apiClient.get<OperationalReport>('/reports/operational', {
      params: reportParams(filters),
    });
  },

  exportCallsCsv: async (filters: ReportFilters): Promise<Blob> => {
    return apiClient.getBlob('/reports/calls.csv', {
      params: reportParams(filters),
    });
  },
};
