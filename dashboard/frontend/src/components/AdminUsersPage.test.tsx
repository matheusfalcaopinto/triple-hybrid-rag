import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AdminUsersPage } from './AdminUsersPage';

vi.mock('../context/AuthContext', () => ({
    useAuth: () => ({ user: { id: 'admin', is_admin: true } }),
}));

afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
});

const users = [{
    id: 'synthetic-user',
    email: 'alice@example.test',
    display_name: 'Alice',
    is_admin: false,
    created_at: '2026-09-11T12:00:00Z',
}];

describe('AdminUsersPage', () => {
    it.each([users, { users }])('renders the user list contract and legacy envelope', async (payload) => {
        const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => payload });
        vi.stubGlobal('fetch', fetchMock);
        render(<AdminUsersPage />);

        expect(await screen.findByText('alice@example.test')).toBeTruthy();
        expect(fetchMock).toHaveBeenCalledWith('/api/admin/users', { credentials: 'include' });
    });

    it('shows an explicit error for an invalid user list response', async () => {
        vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ unexpected: true }) }));
        render(<AdminUsersPage />);

        expect(await screen.findByText('Invalid user list response')).toBeTruthy();
        expect(screen.queryByText('No users found.')).toBeNull();
    });
});
