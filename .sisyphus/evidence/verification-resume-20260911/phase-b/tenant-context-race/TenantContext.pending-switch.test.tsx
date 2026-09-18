import React from 'react';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { TenantSummary, UserPublic } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/types';
import { TenantProvider } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/context/TenantContext';
import { useTenant } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/context/useTenant';

const authState = vi.hoisted(() => ({
  user: {
    id: 'user-1',
    email: 'admin@example.com',
    display_name: null,
    is_admin: true,
    created_at: null,
  } as UserPublic,
  tenants: [
    { id: 'tenant-a', display_name: 'Tenant A', role: 'admin' },
    { id: 'tenant-b', display_name: 'Tenant B', role: 'member' },
  ] as TenantSummary[],
}));

vi.mock('/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/context/AuthContext', () => ({
  useAuth: () => ({
    user: authState.user,
    tenants: authState.tenants,
    isLoading: false,
    error: null,
    login: vi.fn(),
    logout: vi.fn(),
    refreshUser: vi.fn(),
  }),
}));

function dashboardSession(currentTenant: string, subjectId = 'user-1') {
  return {
    session_id: 'session-1',
    tenant_id: 'tenant-a',
    subject_id: subjectId,
    state: { current_tenant: currentTenant },
    metadata: {},
    last_trace_id: null,
    expires_at: null,
    created_at: '2026-09-11T00:00:00Z',
    updated_at: '2026-09-11T00:00:00Z',
  };
}

function Probe() {
  const tenant = useTenant();
  return (
    <dl>
      <dt>tenant</dt>
      <dd data-testid="tenant-id">{tenant.tenantId}</dd>
      <dt>subject</dt>
      <dd data-testid="subject-id">{tenant.subjectId}</dd>
      <dt>ready</dt>
      <dd data-testid="ready">{String(tenant.isReady)}</dd>
      <dt>loading</dt>
      <dd data-testid="loading">{String(tenant.loading)}</dd>
      <dt>actions</dt>
      <dd><button type="button" onClick={() => void tenant.setTenantId('tenant-b')}>tenant b</button></dd>
    </dl>
  );
}

describe('TenantProvider pending initial lookup tenant switch race', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('marks the selected tenant ready when PATCH succeeds after invalidating a pending initial GET', async () => {
    let resolveInitialGet!: (value: { ok: boolean; json: () => Promise<{ session: ReturnType<typeof dashboardSession> }> }) => void;
    let resolvePatch!: (value: { ok: boolean; json: () => Promise<{ session: ReturnType<typeof dashboardSession> }> }) => void;
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/session/current') && options?.method === 'PATCH') {
        return new Promise((resolve) => { resolvePatch = resolve; });
      }
      if (String(url).endsWith('/session/current')) {
        return new Promise((resolve) => { resolveInitialGet = resolve; });
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<TenantProvider><Probe /></TenantProvider>);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId('loading').textContent).toBe('true');
    expect(screen.getByTestId('ready').textContent).toBe('false');

    fireEvent.click(screen.getByText('tenant b'));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b');

    resolvePatch({ ok: true, json: async () => ({ session: dashboardSession('tenant-b') }) });
    await waitFor(() => expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b'));

    resolveInitialGet({ ok: true, json: async () => ({ session: dashboardSession('tenant-a') }) });
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b');
    expect(screen.getByTestId('loading').textContent).toBe('false');
    expect(screen.getByTestId('ready').textContent).toBe('true');
  });
});

describe('TenantProvider old-user pending PATCH guard', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    authState.user = {
      id: 'user-1',
      email: 'admin@example.com',
      display_name: null,
      is_admin: true,
      created_at: null,
    } as UserPublic;
    authState.tenants = [
      { id: 'tenant-a', display_name: 'Tenant A', role: 'admin' },
      { id: 'tenant-b', display_name: 'Tenant B', role: 'member' },
    ] as TenantSummary[];
  });

  it('does not apply an old-user PATCH response after the authenticated user changes', async () => {
    let resolveOldPatch!: (value: { ok: boolean; json: () => Promise<{ session: ReturnType<typeof dashboardSession> }> }) => void;
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/session/current') && options?.method === 'PATCH') {
        return new Promise((resolve) => { resolveOldPatch = resolve; });
      }
      if (String(url).endsWith('/session/current')) {
        const subject = authState.user?.id ?? 'missing';
        const tenant = authState.tenants[0]?.id ?? '';
        return Promise.resolve({ ok: true, json: async () => ({ session: dashboardSession(tenant, subject) }) });
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const rendered = render(<TenantProvider><Probe /></TenantProvider>);
    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-a');

    fireEvent.click(screen.getByText('tenant b'));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b');

    authState.user = {
      id: 'user-2',
      email: 'next@example.com',
      display_name: null,
      is_admin: false,
      created_at: null,
    } as UserPublic;
    authState.tenants = [{ id: 'tenant-c', display_name: 'Tenant C', role: 'member' }] as TenantSummary[];

    rendered.rerender(<TenantProvider><Probe /></TenantProvider>);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-c'));
    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));

    resolveOldPatch({ ok: true, json: async () => ({ session: dashboardSession('tenant-b', 'user-1') }) });
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-c');
    expect(screen.getByTestId('subject-id').textContent).toBe('user-2');
    expect(screen.getByTestId('ready').textContent).toBe('true');
    expect(screen.getByTestId('loading').textContent).toBe('false');
  });
});
