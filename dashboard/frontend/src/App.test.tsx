import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App';

const tenantContextState = vi.hoisted(() => ({
  value: {
    tenantId: 'tenant-a',
    subjectId: 'user-1',
    session: null,
    loading: false,
    isReady: true,
    error: null,
    persistenceDegraded: false,
    persistenceMessage: null,
    setTenantId: vi.fn(),
    refreshSession: vi.fn(),
  },
}));

const metricsState = vi.hoisted(() => ({
  fetchMetrics: vi.fn(),
  useMetricsTenantIds: [] as Array<string | null | undefined>,
}));

vi.mock('./context/AuthContext', () => ({
  useAuth: () => ({
    user: { id: 'user-1', email: 'admin@example.com', is_admin: true },
    tenants: [{ id: 'tenant-a', display_name: 'Tenant A', role: 'admin' }],
    isLoading: false,
  }),
}));

vi.mock('./context/TenantContext', () => ({
  TenantProvider: ({ children }: { children: React.ReactNode }) => children,
}));

vi.mock('./context/useTenant', () => ({
  useTenant: () => tenantContextState.value,
}));

vi.mock('./hooks/useApi', () => ({
  useMetrics: (tenantId?: string | null) => {
    metricsState.useMetricsTenantIds.push(tenantId);
    return { data: null, fetchMetrics: metricsState.fetchMetrics };
  },
}));

vi.mock('./components/Sidebar', () => ({
  Sidebar: ({ currentPage, onNavigate }: { currentPage: string; onNavigate: (page: string) => void }) => (
    <nav aria-label="Test navigation">
      <span>Current: {currentPage}</span>
      <button onClick={() => onNavigate('analytics')}>Analytics</button>
      <button onClick={() => onNavigate('providers')}>Providers</button>
    </nav>
  ),
}));

vi.mock('./components/LoginPage', () => ({
  LoginPage: () => <div>Login page</div>,
}));

vi.mock('./components/MetricsDashboard', () => ({
  MetricsDashboard: () => <div>Dashboard page</div>,
}));

vi.mock('./components/AnalyticsPanel', () => ({
  AnalyticsPanel: () => <div>Analytics page</div>,
}));

vi.mock('./components/ProvidersPage', () => {
  throw new Error('provider chunk failed');
});

describe('App shell lazy navigation', () => {
  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
    vi.unstubAllGlobals();
    metricsState.useMetricsTenantIds = [];
    tenantContextState.value = {
      tenantId: 'tenant-a',
      subjectId: 'user-1',
      session: null,
      loading: false,
      isReady: true,
      error: null,
      persistenceDegraded: false,
      persistenceMessage: null,
      setTenantId: vi.fn(),
      refreshSession: vi.fn(),
    };
  });

  it('loads the selected page after sidebar navigation', async () => {
    render(<App />);

    expect(await screen.findByText('Dashboard page')).toBeTruthy();
    expect(screen.queryByText('Analytics page')).toBeNull();

    fireEvent.click(screen.getByText('Analytics'));

    expect(await screen.findByText('Analytics page')).toBeTruthy();
    expect(screen.queryByText('Dashboard page')).toBeNull();
  });

  it('loads metrics only for a ready authorized tenant', async () => {
    render(<App />);

    expect(await screen.findByText('Dashboard page')).toBeTruthy();
    await waitFor(() => expect(metricsState.fetchMetrics).toHaveBeenCalled());
    expect(metricsState.useMetricsTenantIds).toContain('tenant-a');
    expect(metricsState.useMetricsTenantIds).not.toContain('default');
  });

  it('does not request metrics while tenant membership and session are still loading', async () => {
    tenantContextState.value = {
      ...tenantContextState.value,
      tenantId: 'default',
      loading: true,
      isReady: false,
    };

    render(<App />);

    expect(await screen.findByText('Dashboard page')).toBeTruthy();
    expect(metricsState.useMetricsTenantIds).toEqual([null]);
    expect(metricsState.fetchMetrics).not.toHaveBeenCalled();
  });

  it('does not request metrics for an authenticated user with no tenant membership', async () => {
    tenantContextState.value = {
      ...tenantContextState.value,
      tenantId: '',
      loading: false,
      isReady: true,
    };

    render(<App />);

    expect(await screen.findByText('Dashboard page')).toBeTruthy();
    expect(metricsState.useMetricsTenantIds).toEqual([null]);
    expect(metricsState.fetchMetrics).not.toHaveBeenCalled();
  });

  it('shows a real page reload action when a lazy page fails', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    const originalWindow = window;
    const reload = vi.fn();
    window.location.hash = 'stale-fragment';

    try {
      render(<App />);
      expect(await screen.findByText('Dashboard page')).toBeTruthy();

      fireEvent.click(screen.getByText('Providers'));

      const alert = await screen.findByRole('alert');
      const reloadButton = screen.getByRole('button', { name: 'Reload page' }) as HTMLButtonElement;

      expect(alert.textContent).toContain('Failed to load this page.');
      expect(screen.queryByRole('link', { name: 'Reload page' })).toBeNull();
      expect(reloadButton.type).toBe('button');

      vi.stubGlobal(
        'window',
        new Proxy(originalWindow, {
          get(target, property, receiver) {
            if (property === 'location') {
              return { ...target.location, reload };
            }
            return Reflect.get(target, property, receiver);
          },
        }),
      );
      fireEvent.click(reloadButton);

      expect(reload).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
      window.location.hash = '';
      consoleError.mockRestore();
    }
  });
});
