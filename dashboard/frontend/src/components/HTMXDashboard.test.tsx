import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import HTMXDashboard from './HTMXDashboard';

const tenantState = vi.hoisted(() => ({ tenantId: 'tenant-a' }));

vi.mock('../context/useTenant', () => ({
  useTenant: () => ({ tenantId: tenantState.tenantId }),
}));

vi.mock('../context/tenantHelpers', () => ({
  getApiBase: () => '/api',
}));

afterEach(() => {
  cleanup();
  tenantState.tenantId = 'tenant-a';
  vi.unstubAllEnvs();
});

describe('HTMXDashboard', () => {
  it('opens the same-origin htmx iframe through the selected tenant and remounts when it changes', () => {
    const { rerender } = render(<HTMXDashboard />);
    const firstIframe = screen.getByTitle('HTMX Dashboard');
    expect(firstIframe.getAttribute('src')).toBe('/htmx/?tenant_id=tenant-a');

    tenantState.tenantId = 'tenant-b/with space';
    rerender(<HTMXDashboard />);

    const secondIframe = screen.getByTitle('HTMX Dashboard');
    expect(secondIframe.getAttribute('src')).toBe(
      '/htmx/?tenant_id=tenant-b%2Fwith%20space',
    );
    expect(secondIframe).not.toBe(firstIframe);
  });

  it('normalizes explicit api origins before building the htmx URL', () => {
    vi.stubEnv('VITE_API_BASE_URL', 'https://dashboard.example.test/api/');
    render(<HTMXDashboard />);

    expect(screen.getByTitle('HTMX Dashboard').getAttribute('src')).toBe(
      'https://dashboard.example.test/htmx/?tenant_id=tenant-a',
    );
  });
});
