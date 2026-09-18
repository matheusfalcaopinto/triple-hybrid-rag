import { cleanup, fireEvent, render, screen, waitFor } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/node_modules/@testing-library/react/dist/index.js';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthProvider, useAuth } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/context/AuthContext';
import type { UserWithTenants } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/types';

function okJson<T>(payload: T) {
  return { ok: true, status: 200, json: async () => payload };
}

function Probe() {
  const auth = useAuth();
  return (
    <div>
      <output data-testid="user-id">{auth.user?.id ?? 'none'}</output>
      <output data-testid="loading">{String(auth.isLoading)}</output>
      <output data-testid="error">{auth.error ?? ''}</output>
      <button type="button" onClick={() => void auth.login('two@example.com', 'secret').catch(() => undefined)}>login two</button>
    </div>
  );
}

describe('AuthProvider login rejection after pending refresh', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('must clear loading and surface an error when login transport fails after invalidating an initial refresh', async () => {
    let resolveMe!: (value: ReturnType<typeof okJson<UserWithTenants>>) => void;
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return new Promise((resolve) => { resolveMe = resolve; });
      }
      if (String(url).endsWith('/auth/login') && options?.method === 'POST') {
        return Promise.reject(new Error('network down'));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<AuthProvider><Probe /></AuthProvider>);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByText('login two'));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));

    resolveMe(okJson({
      id: 'old-user',
      email: 'old@example.com',
      display_name: 'Old User',
      is_admin: true,
      created_at: '2026-09-11T00:00:00Z',
      tenants: [{ id: 'tenant-a', display_name: 'Tenant A', role: 'admin' }],
    }));
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.getByTestId('user-id').textContent).toBe('none');
    expect.soft(screen.getByTestId('error').textContent).toBe('Connection failed');
    expect.soft(screen.getByTestId('loading').textContent).toBe('false');
  });
});
