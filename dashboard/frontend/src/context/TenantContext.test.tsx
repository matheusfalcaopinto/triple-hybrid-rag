import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { TenantProvider } from './TenantContext';
import { useTenant } from './useTenant';
import type { TenantSummary, UserPublic } from '../types';

const authState = vi.hoisted(() => ({
  user: {
    id: 'user-1',
    email: 'admin@example.com',
    display_name: null,
    is_admin: true,
    created_at: null,
  } as UserPublic,
  tenants: [{ id: 'tenant-a', display_name: 'Tenant A', role: 'admin' }] as TenantSummary[],
}));

vi.mock('./AuthContext', () => ({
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

async function flushPromises() {
  await new Promise((resolve) => setTimeout(resolve, 0));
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
      <dd>
        <button type="button" onClick={() => void tenant.setTenantId('tenant-b')}>tenant b</button>
        <button type="button" onClick={() => void tenant.setTenantId('tenant-c')}>tenant c</button>
      </dd>
    </dl>
  );
}

describe('TenantProvider authenticated tenant readiness', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    authState.user = {
      id: 'user-1',
      email: 'admin@example.com',
      display_name: null,
      is_admin: true,
      created_at: null,
    };
    authState.tenants = [{ id: 'tenant-a', display_name: 'Tenant A', role: 'admin' }];
  });

  it('starts unready and never exposes the default fallback while session lookup is pending', () => {
    vi.stubGlobal('fetch', vi.fn(() => new Promise(() => undefined)));

    render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-a');
    expect(screen.getByTestId('subject-id').textContent).toBe('user-1');
    expect(screen.getByTestId('ready').textContent).toBe('false');
    expect(screen.getByTestId('loading').textContent).toBe('true');
    expect(screen.getByTestId('tenant-id').textContent).not.toBe('default');
  });

  it('restores an authorized persisted session tenant after lookup settles', async () => {
    authState.tenants = [
      { id: 'tenant-a', display_name: 'Tenant A', role: 'admin' },
      { id: 'tenant-b', display_name: 'Tenant B', role: 'member' },
    ];
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        session: dashboardSession('tenant-b'),
      }),
    }));

    render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b');
  });

  it('settles with no tenant for an authenticated user with zero memberships', async () => {
    authState.tenants = [];
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ session: null }),
    }));

    render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('');
    expect(screen.getByTestId('subject-id').textContent).toBe('user-1');
    expect(screen.getByTestId('tenant-id').textContent).not.toBe('default');
  });

  it('marks the previous tenant unready immediately when the authenticated user changes', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce({
      ok: true,
      json: async () => ({ session: null }),
    });
    vi.stubGlobal('fetch', fetchMock);

    const rendered = render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-a');

    authState.user = {
      id: 'user-2',
      email: 'next@example.com',
      display_name: null,
      is_admin: false,
      created_at: null,
    };
    authState.tenants = [{ id: 'tenant-b', display_name: 'Tenant B', role: 'member' }];
    fetchMock.mockImplementationOnce(() => new Promise(() => undefined));

    rendered.rerender(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    expect(screen.getByTestId('ready').textContent).toBe('false');
    expect(screen.getByTestId('tenant-id').textContent).not.toBe('default');
  });

  it('ignores a stale old-user session lookup that resolves after the current user is ready', async () => {
    const pendingLookups: Array<(value: { ok: boolean; json: () => Promise<{ session: null }> }) => void> = [];
    const fetchMock = vi.fn(() => new Promise((resolve) => pendingLookups.push(resolve)));
    vi.stubGlobal('fetch', fetchMock);

    const rendered = render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

    authState.user = {
      id: 'user-2',
      email: 'next@example.com',
      display_name: null,
      is_admin: false,
      created_at: null,
    };
    authState.tenants = [{ id: 'tenant-b', display_name: 'Tenant B', role: 'member' }];

    rendered.rerender(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));

    pendingLookups[1]({ ok: true, json: async () => ({ session: null }) });
    await waitFor(() => expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b'));
    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));

    pendingLookups[0]({ ok: true, json: async () => ({ session: null }) });
    await flushPromises();

    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b');
    expect(screen.getByTestId('subject-id').textContent).toBe('user-2');
    expect(screen.getByTestId('ready').textContent).toBe('true');
    expect(screen.getByTestId('loading').textContent).toBe('false');
  });

  it('serializes rapid tenant switches so the latest selection persists across remount', async () => {
    authState.tenants = [
      { id: 'tenant-a', display_name: 'Tenant A', role: 'admin' },
      { id: 'tenant-b', display_name: 'Tenant B', role: 'member' },
      { id: 'tenant-c', display_name: 'Tenant C', role: 'member' },
    ];
    let durableTenant = 'tenant-a';
    const pendingPatches: Array<{
      tenantId: string;
      resolve: (value: { ok: boolean; json: () => Promise<{ session: ReturnType<typeof dashboardSession> }> }) => void;
    }> = [];
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/session/current') && options?.method !== 'PATCH') {
        return Promise.resolve({ ok: true, json: async () => ({ session: dashboardSession(durableTenant) }) });
      }
      if (String(url).endsWith('/session/current') && options?.method === 'PATCH') {
        const tenantId = JSON.parse(String(options.body)).state.current_tenant;
        return new Promise((resolve) => pendingPatches.push({ tenantId, resolve }));
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const rendered = render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-a');

    fireEvent.click(screen.getByText('tenant b'));
    await waitFor(() => expect(pendingPatches).toHaveLength(1));
    expect(pendingPatches[0].tenantId).toBe('tenant-b');

    fireEvent.click(screen.getByText('tenant c'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-c');

    durableTenant = 'tenant-b';
    pendingPatches[0].resolve({ ok: true, json: async () => ({ session: dashboardSession('tenant-b') }) });

    await waitFor(() => expect(pendingPatches).toHaveLength(2));
    expect(pendingPatches[1].tenantId).toBe('tenant-c');

    durableTenant = 'tenant-c';
    pendingPatches[1].resolve({ ok: true, json: async () => ({ session: dashboardSession('tenant-c') }) });
    await waitFor(() => expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-c'));
    expect(screen.getByTestId('ready').textContent).toBe('true');

    rendered.unmount();
    render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(screen.getByTestId('ready').textContent).toBe('true'));
    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-c');
  });


  it('becomes ready after switching tenant while the initial session lookup is still pending', async () => {
    authState.tenants = [
      { id: 'tenant-a', display_name: 'Tenant A', role: 'admin' },
      { id: 'tenant-b', display_name: 'Tenant B', role: 'member' },
    ];
    const pendingLookups: Array<(value: { ok: boolean; json: () => Promise<{ session: ReturnType<typeof dashboardSession> }> }) => void> = [];
    const fetchMock = vi.fn((url: string, options?: RequestInit) => {
      if (String(url).endsWith('/session/current') && options?.method !== 'PATCH') {
        return new Promise((resolve) => pendingLookups.push(resolve));
      }
      if (String(url).endsWith('/session/current') && options?.method === 'PATCH') {
        return Promise.resolve({ ok: true, json: async () => ({ session: dashboardSession('tenant-b') }) });
      }
      throw new Error(`Unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <TenantProvider>
        <Probe />
      </TenantProvider>,
    );

    await waitFor(() => expect(pendingLookups).toHaveLength(1));
    expect(screen.getByTestId('loading').textContent).toBe('true');
    expect(screen.getByTestId('ready').textContent).toBe('false');

    fireEvent.click(screen.getByText('tenant b'));

    await waitFor(() => expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b'));
    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'));
    expect(screen.getByTestId('ready').textContent).toBe('true');

    pendingLookups[0]({ ok: true, json: async () => ({ session: dashboardSession('tenant-a') }) });
    await flushPromises();

    expect(screen.getByTestId('tenant-id').textContent).toBe('tenant-b');
    expect(screen.getByTestId('ready').textContent).toBe('true');
    expect(screen.getByTestId('loading').textContent).toBe('false');
  });

});
