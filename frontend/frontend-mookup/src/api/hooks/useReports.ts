import { useQuery } from '@tanstack/react-query';
import { reportsApi } from '../services/reports';
import type { ReportFilters } from '../types';

export const reportKeys = {
  all: ['reports'] as const,
  operational: (filters: ReportFilters) => [...reportKeys.all, 'operational', filters] as const,
};

export function useOperationalReport(filters: ReportFilters, enabled = true) {
  return useQuery({
    queryKey: reportKeys.operational(filters),
    queryFn: () => reportsApi.getOperational(filters),
    enabled: enabled && Boolean(filters.establishment_id) && Boolean(filters.days),
  });
}
