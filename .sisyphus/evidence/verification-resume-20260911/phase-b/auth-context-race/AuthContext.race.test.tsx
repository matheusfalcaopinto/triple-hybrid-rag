import React from 'react';
import { cleanup, render, screen, fireEvent, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthProvider, useAuth } from '/mnt/nvme1tb/repos/triple-hybrid-rag/dashboard/frontend/src/context/AuthContext';

type PendingFetch = {
  url: string;
  options?: RequestInit;
  resolve: (response: Response) => void;
};

const userA = {
  id: 'old-user',
  email: 'old@example.test',
  display_name: 'Old User',
  is_admin: false,
  created_at: '2026-09-11T00:00:00Z',
};
const userB = {
  id: 'new-user',
  email: 'new@example.test',
  display_name: 'New User',
  is_admin: true,
  created_at: '2026-09-11T00:00:00Z',
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function Harness() {
  const auth = useAuth();
  return (
    <div>
      <div data-testid="user">{auth.user ? auth.user.email : 'none'}</div>
      <div data-testid="loading">{auth.isLoading ? 'loading' : 'idle'}</div>
      <button type="button" onClick={() => void auth.logout()}>logout</button>
      <button type="button" onClick={() => void auth.login('new@example.test', 'secret')}>login</button>
    </div>
  );
}

describe('AuthContext request ordering', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('does not let a stale /auth/me response repopulate user after logout', async () => {
    const pending: PendingFetch[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation((url, options) => new Promise<Response>((resolve) => {
      pending.push({ url: String(url), options, resolve });
    }));

    render(<AuthProvider><Harness /></AuthProvider>);
    await waitFor(() => expect(pending.some((request) => request.url.endsWith('/auth/me'))).toBe(true));

    fireEvent.click(screen.getByRole('button', { name: 'logout' }));
    await waitFor(() => expect(pending.some((request) => request.url.endsWith('/auth/logout'))).toBe(true));
    pending.find((request) => request.url.endsWith('/auth/logout'))!.resolve(jsonResponse({ ok: true }));
    await waitFor(() => expect(screen.getByTestId('user').textContent).toBe('none'));

    pending.find((request) => request.url.endsWith('/auth/me'))!.resolve(jsonResponse({ ...userA, tenants: [] }));

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('idle'));
    expect(screen.getByTestId('user').textContent).toBe('none');
  });

  it('does not let an older /auth/me response overwrite a newer login user', async () => {
    const pending: PendingFetch[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation((url, options) => new Promise<Response>((resolve) => {
      pending.push({ url: String(url), options, resolve });
    }));

    render(<AuthProvider><Harness /></AuthProvider>);
    await waitFor(() => expect(pending.some((request) => request.url.endsWith('/auth/me'))).toBe(true));

    fireEvent.click(screen.getByRole('button', { name: 'login' }));
    await waitFor(() => expect(pending.some((request) => request.url.endsWith('/auth/login'))).toBe(true));
    pending.find((request) => request.url.endsWith('/auth/login'))!.resolve(jsonResponse({ user: userB, tenants: [] }));
    await waitFor(() => expect(screen.getByTestId('user').textContent).toBe('new@example.test'));

    pending.find((request) => request.url.endsWith('/auth/me'))!.resolve(jsonResponse({ ...userA, tenants: [] }));
    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('idle'));
    expect(screen.getByTestId('user').textContent).toBe('new@example.test');
  });
});
