import { useCallback, useEffect, useRef, useState } from 'react';
import { API_BASE } from '../hooks/apiUtils';
import { useAuth } from '../context/AuthContext';
import type { UserPublic } from '../types';

interface UserListResponse {
    users: UserPublic[];
}

interface CreateUserPayload {
    email: string;
    password: string;
    display_name: string;
    is_admin: boolean;
}

interface ResetPasswordPayload {
    password: string;
}

type ModalKind = 'create' | 'delete' | 'reset-password' | null;

function formatDate(dateString: string | null): string {
    if (!dateString) return '—';
    const parsed = new Date(dateString);
    return Number.isNaN(parsed.getTime()) ? '—' : parsed.toLocaleDateString();
}

export function AdminUsersPage() {
    const { user } = useAuth();
    const [users, setUsers] = useState<UserPublic[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

    const [modal, setModal] = useState<ModalKind>(null);
    const [selectedUser, setSelectedUser] = useState<UserPublic | null>(null);

    // Create form state
    const [createEmail, setCreateEmail] = useState('');
    const [createPassword, setCreatePassword] = useState('');
    const [createDisplayName, setCreateDisplayName] = useState('');
    const [createIsAdmin, setCreateIsAdmin] = useState(false);

    // Reset password form state
    const [resetPassword, setResetPassword] = useState('');

    const [actionLoading, setActionLoading] = useState(false);

    const adminGuard = user?.is_admin !== true;
    const initialized = useRef(false);
    useEffect(() => { initialized.current = true; }, []);

    const fetchUsers = useCallback(async () => {
        setLoading(true);
        setError(null);
        try {
            const response = await fetch(`${API_BASE}/admin/users`, {
                credentials: 'include',
            });
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                throw new Error(detail || `HTTP ${response.status}`);
            }
            const data: UserPublic[] | UserListResponse = await response.json();
            const listedUsers = Array.isArray(data) ? data : data?.users;
            if (!Array.isArray(listedUsers)) {
                throw new Error('Invalid user list response');
            }
            setUsers(listedUsers);
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Failed to load users';
            setError(message);
            setUsers([]);
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => {
        if (!initialized.current) return;
        if (!adminGuard) {
            void Promise.resolve().then(fetchUsers);
        }
    }, [adminGuard, fetchUsers]);

    const clearCreateForm = () => {
        setCreateEmail('');
        setCreatePassword('');
        setCreateDisplayName('');
        setCreateIsAdmin(false);
    };

    const clearResetForm = () => {
        setResetPassword('');
    };

    const handleCreate = async () => {
        if (!createEmail.trim() || !createPassword.trim()) {
            setMessage({ type: 'error', text: 'Email and password are required' });
            return;
        }
        setActionLoading(true);
        setMessage(null);
        try {
            const payload: CreateUserPayload = {
                email: createEmail.trim(),
                password: createPassword,
                display_name: createDisplayName.trim() || createEmail.trim(),
                is_admin: createIsAdmin,
            };
            const response = await fetch(`${API_BASE}/admin/users`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                credentials: 'include',
                body: JSON.stringify(payload),
            });
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                throw new Error(detail || `HTTP ${response.status}`);
            }
            await fetchUsers();
            setModal(null);
            clearCreateForm();
            setError('');
            setMessage({ type: 'success', text: 'User created successfully' });
        } catch (err) {
            const msg = err instanceof Error ? err.message : 'Failed to create user';
            setMessage({ type: 'error', text: msg });
        } finally {
            setActionLoading(false);
        }
    };

    const handlePromote = async (target: UserPublic) => {
        setActionLoading(true);
        setMessage(null);
        try {
            const response = await fetch(`${API_BASE}/admin/users/${encodeURIComponent(target.id)}/promote`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                credentials: 'include',
            });
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                throw new Error(detail || `HTTP ${response.status}`);
            }
            await fetchUsers();
            setError('');
            setMessage({ type: 'success', text: `${target.email} promoted to admin` });
        } catch (err) {
            const msg = err instanceof Error ? err.message : 'Failed to promote user';
            setMessage({ type: 'error', text: msg });
        } finally {
            setActionLoading(false);
        }
    };

    const handleDemote = async (target: UserPublic) => {
        setActionLoading(true);
        setMessage(null);
        try {
            const response = await fetch(`${API_BASE}/admin/users/${encodeURIComponent(target.id)}/demote`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                credentials: 'include',
            });
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                throw new Error(detail || `HTTP ${response.status}`);
            }
            await fetchUsers();
            setError('');
            setMessage({ type: 'success', text: `${target.email} demoted from admin` });
        } catch (err) {
            const msg = err instanceof Error ? err.message : 'Failed to demote user';
            setMessage({ type: 'error', text: msg });
        } finally {
            setActionLoading(false);
        }
    };

    const confirmDelete = (target: UserPublic) => {
        setSelectedUser(target);
        setModal('delete');
    };

    const handleDelete = async () => {
        if (!selectedUser) return;
        setActionLoading(true);
        setMessage(null);
        try {
            const response = await fetch(`${API_BASE}/admin/users/${encodeURIComponent(selectedUser.id)}`, {
                method: 'DELETE',
                credentials: 'include',
            });
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                throw new Error(detail || `HTTP ${response.status}`);
            }
            await fetchUsers();
            setModal(null);
            setSelectedUser(null);
            setError('');
            setMessage({ type: 'success', text: `${selectedUser.email} deleted` });
        } catch (err) {
            const msg = err instanceof Error ? err.message : 'Failed to delete user';
            setMessage({ type: 'error', text: msg });
        } finally {
            setActionLoading(false);
        }
    };

    const openResetPassword = (target: UserPublic) => {
        setSelectedUser(target);
        clearResetForm();
        setModal('reset-password');
    };

    const handleResetPassword = async () => {
        if (!selectedUser || !resetPassword.trim()) {
            setMessage({ type: 'error', text: 'New password is required' });
            return;
        }
        setActionLoading(true);
        setMessage(null);
        try {
            const payload: ResetPasswordPayload = { password: resetPassword };
            const response = await fetch(
                `${API_BASE}/admin/users/${encodeURIComponent(selectedUser.id)}/reset-password`,
                {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    credentials: 'include',
                    body: JSON.stringify(payload),
                },
            );
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                throw new Error(detail || `HTTP ${response.status}`);
            }
            await fetchUsers();
            setModal(null);
            setSelectedUser(null);
            clearResetForm();
            setError('');
            setMessage({ type: 'success', text: `Password reset for ${selectedUser.email}` });
        } catch (err) {
            const msg = err instanceof Error ? err.message : 'Failed to reset password';
            setMessage({ type: 'error', text: msg });
        } finally {
            setActionLoading(false);
        }
    };

    const closeModal = () => {
        setModal(null);
        setSelectedUser(null);
        clearCreateForm();
        clearResetForm();
    };

    // Admin guard: redirect non-admin users
    if (adminGuard) {
        return (
            <div className="animate-fadeIn">
                <div className="page-header">
                    <h2>Admin: User Management</h2>
                    <p>Access denied. Admin privileges required.</p>
                </div>
                <div className="empty-state">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ width: 48, height: 48, color: 'var(--color-error)' }}>
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                    </svg>
                    <p>You do not have permission to access this page.</p>
                </div>
            </div>
        );
    }

    return (
        <div className="animate-fadeIn">
            <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', gap: 'var(--space-4)', alignItems: 'flex-start' }}>
                <div>
                    <h2>Admin: User Management</h2>
                    <p>Create, manage, and remove users.</p>
                </div>
                <div style={{ display: 'flex', gap: 'var(--space-3)' }}>
                    <button type="button" className="btn btn-secondary" onClick={fetchUsers} disabled={loading || actionLoading}>
                        Refresh
                    </button>
                    <button
                        type="button"
                        className="btn btn-primary"
                        onClick={() => { clearCreateForm(); setModal('create'); }}
                        disabled={actionLoading}
                    >
                        Create User
                    </button>
                </div>
            </div>

            {(error || message) && (
                <div className={`config-alert ${error || message?.type === 'error' ? 'config-alert-error' : 'config-alert-success'}`}>
                    {error || message?.text}
                </div>
            )}

            <div className="card">
                {loading ? (
                    <div style={{ display: 'flex', justifyContent: 'center', padding: 'var(--space-12)' }}>
                        <div className="spinner" style={{ width: 32, height: 32, borderWidth: 3 }} />
                    </div>
                ) : error ? null : users.length === 0 ? (
                    <div className="empty-state">
                        <p>No users found.</p>
                    </div>
                ) : (
                    <div className="table-container">
                        <table className="table">
                            <thead>
                                <tr>
                                    <th>Email</th>
                                    <th>Display Name</th>
                                    <th>Admin</th>
                                    <th>Created</th>
                                    <th style={{ width: 1 }}>Actions</th>
                                </tr>
                            </thead>
                            <tbody>
                                {users.map((u) => (
                                    <tr key={u.id}>
                                        <td>{u.email}</td>
                                        <td>{u.display_name || '—'}</td>
                                        <td>
                                            {u.is_admin ? (
                                                <span className="badge badge-purple">Admin</span>
                                            ) : (
                                                <span className="badge" style={{ background: 'rgba(148,163,184,0.15)', color: 'var(--color-text-tertiary)' }}>
                                                    User
                                                </span>
                                            )}
                                        </td>
                                        <td>{formatDate(u.created_at)}</td>
                                        <td>
                                            <div style={{ display: 'flex', gap: 'var(--space-2)', whiteSpace: 'nowrap' }}>
                                                {u.is_admin ? (
                                                    <button
                                                        type="button"
                                                        className="btn btn-sm btn-secondary"
                                                        onClick={() => handleDemote(u)}
                                                        disabled={actionLoading}
                                                    >
                                                        Demote
                                                    </button>
                                                ) : (
                                                    <button
                                                        type="button"
                                                        className="btn btn-sm btn-secondary"
                                                        onClick={() => handlePromote(u)}
                                                        disabled={actionLoading}
                                                    >
                                                        Promote
                                                    </button>
                                                )}
                                                <button
                                                    type="button"
                                                    className="btn btn-sm btn-secondary"
                                                    onClick={() => openResetPassword(u)}
                                                    disabled={actionLoading}
                                                >
                                                    Reset Pwd
                                                </button>
                                                <button
                                                    type="button"
                                                    className="btn btn-sm btn-danger"
                                                    onClick={() => confirmDelete(u)}
                                                    disabled={actionLoading}
                                                >
                                                    Delete
                                                </button>
                                            </div>
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </div>

            {/* Create User Modal */}
            {modal === 'create' && (
                <div className="modal-overlay" onClick={closeModal}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Create User</h3>
                            <button type="button" className="modal-close" onClick={closeModal} aria-label="Close">
                                ✕
                            </button>
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                            <label className="form-group">
                                <span className="form-label">Email</span>
                                <input
                                    className="form-input"
                                    type="email"
                                    value={createEmail}
                                    onChange={(e) => setCreateEmail(e.target.value)}
                                    placeholder="user@example.com"
                                />
                            </label>
                            <label className="form-group">
                                <span className="form-label">Password</span>
                                <input
                                    className="form-input"
                                    type="password"
                                    value={createPassword}
                                    onChange={(e) => setCreatePassword(e.target.value)}
                                    placeholder="Enter password"
                                />
                            </label>
                            <label className="form-group">
                                <span className="form-label">Display Name</span>
                                <input
                                    className="form-input"
                                    type="text"
                                    value={createDisplayName}
                                    onChange={(e) => setCreateDisplayName(e.target.value)}
                                    placeholder="Display name (defaults to email)"
                                />
                            </label>
                            <label className="form-group" style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                                <input
                                    type="checkbox"
                                    checked={createIsAdmin}
                                    onChange={(e) => setCreateIsAdmin(e.target.checked)}
                                    style={{ width: 18, height: 18, accentColor: 'var(--color-accent-primary)' }}
                                />
                                <span className="form-label" style={{ marginBottom: 0 }}>Admin privileges</span>
                            </label>
                        </div>
                        <div className="modal-footer">
                            <button type="button" className="btn btn-secondary" onClick={closeModal} disabled={actionLoading}>
                                Cancel
                            </button>
                            <button type="button" className="btn btn-primary" onClick={handleCreate} disabled={actionLoading}>
                                {actionLoading ? 'Creating...' : 'Create User'}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {/* Delete Confirmation Modal */}
            {modal === 'delete' && selectedUser && (
                <div className="modal-overlay" onClick={closeModal}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Delete User</h3>
                            <button type="button" className="modal-close" onClick={closeModal} aria-label="Close">
                                ✕
                            </button>
                        </div>
                        <p style={{ color: 'var(--color-text-secondary)', lineHeight: 1.6 }}>
                            Are you sure you want to delete user{' '}
                            <strong style={{ color: 'var(--color-text-primary)' }}>{selectedUser.email}</strong>?
                        </p>
                        <p style={{ color: 'var(--color-warning)', fontSize: 'var(--text-sm)', marginTop: 'var(--space-3)' }}>
                            This action cannot be undone.
                        </p>
                        <div className="modal-footer">
                            <button type="button" className="btn btn-secondary" onClick={closeModal} disabled={actionLoading}>
                                Cancel
                            </button>
                            <button type="button" className="btn btn-danger" onClick={handleDelete} disabled={actionLoading}>
                                {actionLoading ? 'Deleting...' : 'Delete'}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {/* Reset Password Modal */}
            {modal === 'reset-password' && selectedUser && (
                <div className="modal-overlay" onClick={closeModal}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Reset Password</h3>
                            <button type="button" className="modal-close" onClick={closeModal} aria-label="Close">
                                ✕
                            </button>
                        </div>
                        <p style={{ color: 'var(--color-text-secondary)', marginBottom: 'var(--space-4)' }}>
                            Reset password for <strong style={{ color: 'var(--color-text-primary)' }}>{selectedUser.email}</strong>
                        </p>
                        <label className="form-group">
                            <span className="form-label">New Password</span>
                            <input
                                className="form-input"
                                type="password"
                                value={resetPassword}
                                onChange={(e) => setResetPassword(e.target.value)}
                                placeholder="Enter new password"
                            />
                        </label>
                        <div className="modal-footer">
                            <button type="button" className="btn btn-secondary" onClick={closeModal} disabled={actionLoading}>
                                Cancel
                            </button>
                            <button type="button" className="btn btn-primary" onClick={handleResetPassword} disabled={actionLoading}>
                                {actionLoading ? 'Resetting...' : 'Reset Password'}
                            </button>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
