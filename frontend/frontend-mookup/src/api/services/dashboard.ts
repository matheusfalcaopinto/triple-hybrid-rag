/**
 * Dashboard API service contract for the mock UI; endpoints may be absent until the control plane grows this surface.
 */

import { apiClient } from '../client';
import type {
  DashboardKPI,
  DashboardMetrics,
  DashboardKPIsResponse,
  TimeSeriesPoint,
  AgentUtilization,
  ActivityItem,
  Alert,
} from '../types';

function formatTrendLabel(change?: number | null): string {
  if (change === null || change === undefined) return 'No comparison';
  if (change === 0) return 'No change';
  const sign = change > 0 ? '+' : '';
  return `${sign}${change.toFixed(1)}%`;
}

function toDashboardKPI(label: string, metric: DashboardKPIsResponse[keyof DashboardKPIsResponse] | null | undefined): DashboardKPI | null {
  if (!metric || typeof metric !== 'object' || !('value' in metric)) return null;
  const trend = metric.trend ?? 'stable';
  return {
    label,
    value: metric.value,
    trend,
    trend_label: formatTrendLabel(metric.change),
    trend_direction: trend === 'up' ? 'up' : trend === 'down' ? 'down' : 'neutral',
  };
}

function normalizeKPIs(response: DashboardKPIsResponse): DashboardKPI[] {
  return [
    toDashboardKPI('Total calls', response.total_calls),
    toDashboardKPI('Active calls', response.active_calls),
    toDashboardKPI('Avg duration', response.avg_call_duration),
    toDashboardKPI('Calls/day', response.calls_per_day),
    toDashboardKPI('Conversion', response.conversion_rate),
    toDashboardKPI('Sentiment', response.sentiment_score),
  ].filter((item): item is DashboardKPI => Boolean(item));
}

export const dashboardApi = {
  /**
   * Get all dashboard metrics
   */
  getMetrics: async (): Promise<DashboardMetrics> => {
    return apiClient.get<DashboardMetrics>('/dashboard/metrics');
  },

  /**
   * Get KPIs only
   */
  getKPIs: async (establishmentId: string): Promise<DashboardKPI[]> => {
    const response = await apiClient.get<DashboardKPIsResponse>('/dashboard/kpis', {
      params: { establishment_id: establishmentId },
    });
    return normalizeKPIs(response);
  },

  /**
   * Get call volume chart data
   */
  getCallVolume: async (establishmentId: string, range: '24h' | '7d' | '30d' = '24h'): Promise<TimeSeriesPoint[]> => {
    return apiClient.get<TimeSeriesPoint[]>('/dashboard/call-volume', {
      params: { establishment_id: establishmentId, range },
    });
  },

  /**
   * Get agent utilization
   */
  getAgentUtilization: async (): Promise<AgentUtilization[]> => {
    return apiClient.get<AgentUtilization[]>('/dashboard/agent-utilization');
  },

  /**
   * Get recent activity
   */
  getRecentActivity: async (limit: number = 10): Promise<ActivityItem[]> => {
    return apiClient.get<ActivityItem[]>('/dashboard/activity', {
      params: { limit },
    });
  },

  /**
   * Get alerts
   */
  getAlerts: async (unreadOnly: boolean = false): Promise<Alert[]> => {
    return apiClient.get<Alert[]>('/dashboard/alerts', {
      params: { unread_only: unreadOnly },
    });
  },

  /**
   * Mark alert as read
   */
  markAlertRead: async (alertId: string): Promise<Alert> => {
    return apiClient.patch<Alert>(`/dashboard/alerts/${alertId}`, { is_read: true });
  },

  /**
   * Mark all alerts as read
   */
  markAllAlertsRead: async (): Promise<{ updated: number }> => {
    return apiClient.post<{ updated: number }>('/dashboard/alerts/mark-all-read');
  },

  /**
   * Dismiss alert
   */
  dismissAlert: async (alertId: string): Promise<void> => {
    return apiClient.delete(`/dashboard/alerts/${alertId}`);
  },
};
