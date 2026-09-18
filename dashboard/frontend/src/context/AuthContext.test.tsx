import { useState } from 'react';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthProvider, useAuth } from './AuthContext';
import type { LoginResponse, TenantSummary, UserPublic, UserWithTenants } from '../types';

const tenantA: TenantSummary = { id: 'tenant-a', display_name: 'Tenant A', role: 'admin' };
const tenantB: TenantSummary = { id: 'tenant-b', display_name: 'Tenant B', role: 'member' };

const userOne: UserPublic = {
  id: 'user-1',
  email: 'one@example.com',
  display_name: 'User One',
  is_admin: true,
  created_at: '2026-09-11T00:00:00Z',
};

const userTwo: UserPublic = {
  id: 'user-2',
  email: 'two@example.com',
  display_name: 'User Two',
  is_admin: false,
  created_at: '2026-09-11T00:00:00Z',
};

function meResponse(user: UserPublic, tenants: TenantSummary[]): UserWithTenants {
  return { ...user, tenants };
}

function loginResponse(user: UserPublic, tenants: TenantSummary[]): LoginResponse {
  return { session_id: `session-${user.id}`, user, tenants };
}

function okJson<T>(payload: T) {
  return { ok: true, status: 200, json: async () => payload };
}

function errorJson(status: number, payload: Record<string, unknown> = {}) {
  return { ok: false, status, json: async () => payload };
}

function Probe() {
  const auth = useAuth();
  const [loginResult, setLoginResult] = useState('');
  return (
    <div>
      <output data-testid="user-id">{auth.user?.id ?? 'none'}</output>
      <output data-testid="tenants">{auth.tenants.map((tenant) => tenant.id).join(',')}</output>
      <output data-testid="loading">{String(auth.isLoading)}</output>
      <output data-testid="error">{auth.error ?? ''}</output>
      <output data-testid="login-result">{loginResult}</output>
      <button type="button" onClick={() => void auth.refreshUser()}>refresh</button>
      <button
        type="button"
        onClick={() => {
          void auth
            .login('two@example.com', 'secret')
            .then(() => setLoginResult('resolved'))
            .catch((err: unknown) => {
              setLoginResult(err instanceof Error ? err.message : 'rejected');
            });
        }}
      >login two</button>
      <button type="button" onClick={() => void auth.logout().catch(() => undefined)}>logout</button>
    </div>
  );
}

describe('AuthProvider stale response guards', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('ignores a late /auth/me response after logout starts', async () => {
    const pendingMe: Array<(value: ReturnType<typeof okJson<UserWithTenants>>) => void> = [];
    let logoutStarted = false;
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return new Promise((resolve) => pendingMe.push(resolve));
      }
      if (String(url).endsWith('/auth/logout') && options?.method === 'POST') {
        logoutStarted = true;
        return Promise.resolve(okJson({}));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(pendingMe).toHaveLength(1));
    fireEvent.click(screen.getByText('logout'));
    await waitFor(() => expect(logoutStarted).toBe(true));

    pendingMe[0](okJson(meResponse(userOne, [tenantA])));
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.getByTestId('user-id').textContent).toBe('none');
    expect(screen.getByTestId('tenants').textContent).toBe('');
    expect(screen.getByTestId('loading').textContent).toBe('false');
  });

  it('ignores a late /auth/me response after a newer login succeeds', async () => {
    const pendingMe: Array<(value: ReturnType<typeof okJson<UserWithTenants>>) => void> = [];
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return new Promise((resolve) => pendingMe.push(resolve));
      }
      if (String(url).endsWith('/auth/login') && options?.method === 'POST') {
        return Promise.resolve(okJson(loginResponse(userTwo, [tenantB])));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(pendingMe).toHaveLength(1));
    fireEvent.click(screen.getByText('login two'));
    await waitFor(() => expect(screen.getByTestId('user-id').textContent).toBe('user-2'));

    pendingMe[0](okJson(meResponse(userOne, [tenantA])));
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.getByTestId('user-id').textContent).toBe('user-2');
    expect(screen.getByTestId('tenants').textContent).toBe('tenant-b');
    expect(screen.getByTestId('loading').textContent).toBe('false');
  });

  it('serializes login and logout so a stale successful login cannot override newer logout', async () => {
    let resolveLogin!: (value: ReturnType<typeof okJson<LoginResponse>>) => void;
    let logoutStarted = false;
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return Promise.resolve(errorJson(401));
      }
      if (String(url).endsWith('/auth/login') && options?.method === 'POST') {
        return new Promise((resolve) => { resolveLogin = resolve; });
      }
      if (String(url).endsWith('/auth/logout') && options?.method === 'POST') {
        logoutStarted = true;
        return Promise.resolve(okJson({}));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'));
    fireEvent.click(screen.getByText('login two'));
    await waitFor(() => expect(resolveLogin).toBeTypeOf('function'));
    fireEvent.click(screen.getByText('logout'));
    fireEvent.click(screen.getByText('refresh'));

    expect(logoutStarted).toBe(false);
    resolveLogin(okJson(loginResponse(userTwo, [tenantB])));
    await waitFor(() => expect(logoutStarted).toBe(true));

    expect(screen.getByTestId('user-id').textContent).toBe('none');
    expect(screen.getByTestId('tenants').textContent).toBe('');
    expect(screen.getByTestId('error').textContent).toBe('');
  });

  it('keeps the current user and surfaces an error when current logout fails', async () => {
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return Promise.resolve(okJson(meResponse(userOne, [tenantA])));
      }
      if (String(url).endsWith('/auth/logout') && options?.method === 'POST') {
        return Promise.resolve(errorJson(503));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('user-id').textContent).toBe('user-1'));
    fireEvent.click(screen.getByText('logout'));

    await waitFor(() => expect(screen.getByTestId('error').textContent).toBe('Connection failed'));
    expect(screen.getByTestId('user-id').textContent).toBe('user-1');
    expect(screen.getByTestId('tenants').textContent).toBe('tenant-a');
  });

  it('keeps the current user and surfaces an error when logout fetch rejects', async () => {
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return Promise.resolve(okJson(meResponse(userOne, [tenantA])));
      }
      if (String(url).endsWith('/auth/logout') && options?.method === 'POST') {
        return Promise.reject(new Error('network down'));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('user-id').textContent).toBe('user-1'));
    fireEvent.click(screen.getByText('logout'));

    await waitFor(() => expect(screen.getByTestId('error').textContent).toBe('Connection failed'));
    expect(screen.getByTestId('user-id').textContent).toBe('user-1');
    expect(screen.getByTestId('tenants').textContent).toBe('tenant-a');
    expect(screen.getByTestId('loading').textContent).toBe('false');
  });


  it('clears loading, surfaces connection failure, and rejects login when fetch fails after pending refresh', async () => {
    const pendingMe: Array<(value: ReturnType<typeof okJson<UserWithTenants>>) => void> = [];
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return new Promise((resolve) => pendingMe.push(resolve));
      }
      if (String(url).endsWith('/auth/login') && options?.method === 'POST') {
        return Promise.reject(new Error('network down'));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(pendingMe).toHaveLength(1));
    fireEvent.click(screen.getByText('login two'));

    await waitFor(() => expect(screen.getByTestId('error').textContent).toBe('Connection failed'));
    expect(screen.getByTestId('user-id').textContent).toBe('none');
    expect(screen.getByTestId('tenants').textContent).toBe('');
    expect(screen.getByTestId('loading').textContent).toBe('false');
    expect(screen.getByTestId('login-result').textContent).toBe('Connection failed');

    pendingMe[0](okJson(meResponse(userOne, [tenantA])));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(screen.getByTestId('user-id').textContent).toBe('none');
  });

  it('clears loading, surfaces connection failure, and rejects login when response JSON fails', async () => {
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return Promise.resolve(errorJson(401));
      }
      if (String(url).endsWith('/auth/login') && options?.method === 'POST') {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => {
            throw new Error('invalid json');
          },
        });
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'));
    fireEvent.click(screen.getByText('login two'));

    await waitFor(() => expect(screen.getByTestId('error').textContent).toBe('Connection failed'));
    expect(screen.getByTestId('user-id').textContent).toBe('none');
    expect(screen.getByTestId('tenants').textContent).toBe('');
    expect(screen.getByTestId('loading').textContent).toBe('false');
    expect(screen.getByTestId('login-result').textContent).toBe('Connection failed');
  });

  it('preserves specific 401 login messages', async () => {
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/auth/me')) {
        return Promise.resolve(errorJson(401));
      }
      if (String(url).endsWith('/auth/login') && options?.method === 'POST') {
        return Promise.resolve(errorJson(401, { detail: 'Account disabled' }));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'));
    fireEvent.click(screen.getByText('login two'));

    await waitFor(() => expect(screen.getByTestId('error').textContent).toBe('Account disabled'));
    expect(screen.getByTestId('loading').textContent).toBe('false');
    expect(screen.getByTestId('login-result').textContent).toBe('Account disabled');
  });

});
