/**
 * Dashboard hooks
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEstablishmentId } from '../../contexts';
import { dashboardApi } from '../services/dashboard';

export const dashboardKeys = {
  all: ['dashboard'] as const,
  metrics: () => [...dashboardKeys.all, 'metrics'] as const,
  kpis: () => [...dashboardKeys.all, 'kpis'] as const,
  callVolumes: () => [...dashboardKeys.all, 'call-volume'] as const,
  callVolume: (range: string, establishmentId: string | null) => [...dashboardKeys.callVolumes(), establishmentId, range] as const,
  agentUtilization: () => [...dashboardKeys.all, 'agent-utilization'] as const,
  activity: () => [...dashboardKeys.all, 'activity'] as const,
  alerts: () => [...dashboardKeys.all, 'alerts'] as const,
};

/**
 * Hook to get all dashboard metrics
 */
export function useDashboardMetrics(enabled = true) {
  return useQuery({
    queryKey: dashboardKeys.metrics(),
    queryFn: () => dashboardApi.getMetrics(),
    refetchInterval: 30000, // Refresh every 30 seconds
    enabled,
  });
}

/**
 * Hook to get KPIs only
 */
export function useKPIs(enabled = true) {
  const establishmentId = useEstablishmentId();

  return useQuery({
    queryKey: [...dashboardKeys.kpis(), establishmentId] as const,
    queryFn: () => dashboardApi.getKPIs(establishmentId!),
    refetchInterval: 30000,
    enabled: enabled && Boolean(establishmentId),
  });
}

/**
 * Hook to get call volume chart data
 */
export function useCallVolume(range: '24h' | '7d' | '30d' = '24h', enabled = true) {
  const establishmentId = useEstablishmentId();
  return useQuery({
    queryKey: dashboardKeys.callVolume(range, establishmentId),
    queryFn: () => dashboardApi.getCallVolume(establishmentId!, range),
    refetchInterval: 30000,
    enabled: enabled && Boolean(establishmentId),
  });
}

/**
 * Hook to get agent utilization
 */
export function useAgentUtilization(enabled = true) {
  return useQuery({
    queryKey: dashboardKeys.agentUtilization(),
    queryFn: () => dashboardApi.getAgentUtilization(),
    refetchInterval: 15000, // More frequent for real-time status
    enabled,
  });
}

/**
 * Hook to get recent activity
 */
export function useRecentActivity(limit: number = 10, enabled = true) {
  return useQuery({
    queryKey: dashboardKeys.activity(),
    queryFn: () => dashboardApi.getRecentActivity(limit),
    refetchInterval: 10000,
    enabled,
  });
}

/**
 * Hook to get alerts
 */
export function useAlerts(unreadOnly: boolean = false, enabled = true) {
  return useQuery({
    queryKey: dashboardKeys.alerts(),
    queryFn: () => dashboardApi.getAlerts(unreadOnly),
    refetchInterval: 30000,
    enabled,
  });
}

/**
 * Hook to mark alert as read
 */
export function useMarkAlertRead() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (alertId: string) => dashboardApi.markAlertRead(alertId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: dashboardKeys.alerts() });
    },
  });
}

/**
 * Hook to mark all alerts as read
 */
export function useMarkAllAlertsRead() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: () => dashboardApi.markAllAlertsRead(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: dashboardKeys.alerts() });
    },
  });
}

/**
 * Hook to dismiss alert
 */
export function useDismissAlert() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (alertId: string) => dashboardApi.dismissAlert(alertId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: dashboardKeys.alerts() });
    },
  });
}
