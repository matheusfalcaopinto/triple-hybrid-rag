import { useCallback, useEffect, useMemo, useState } from 'react';
import { useAuth } from '../context/AuthContext';
import type { TenantSummary } from '../types';

// ─── Local Types ───────────────────────────────────────────────────────────────

interface TenantMember {
    user_id: string;
    email: string;
    display_name: string | null;
    role: string;
}

interface MembersResponse {
    members: TenantMember[];
    tenant_id: string;
}

// ─── Constants ─────────────────────────────────────────────────────────────────

const TENANT_ID_REGEX = /^[a-z0-9][a-z0-9-]*[a-z0-9]$/;
const TENANT_ID_MIN = 3;
const TENANT_ID_MAX = 63;

function slugify(value: string): string {
    return value
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, TENANT_ID_MAX);
}

function validateTenantId(id: string): string | null {
    if (id.length < TENANT_ID_MIN || id.length > TENANT_ID_MAX) {
        return `Must be ${TENANT_ID_MIN}-${TENANT_ID_MAX} characters`;
    }
    if (!TENANT_ID_REGEX.test(id)) {
        return 'Use lowercase letters, numbers, and hyphens only (cannot start/end with hyphen)';
    }
    return null;
}

// ─── API Helpers ───────────────────────────────────────────────────────────────

async function apiFetch<T>(url: string, options: RequestInit = {}): Promise<T> {
    const response = await fetch(url, {
        credentials: 'include',
        headers: { 'Content-Type': 'application/json', ...(options.headers as Record<string, string> | undefined) },
        ...options,
    });
    if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
        throw new Error(detail || `HTTP ${response.status}`);
    }
    return response.json() as Promise<T>;
}

// ─── Sub-Components ────────────────────────────────────────────────────────────

function ConfirmModal({
    title,
    message,
    confirmLabel,
    confirmDanger,
    confirmDisabled,
    onConfirm,
    onCancel,
}: {
    title: string;
    message: React.ReactNode;
    confirmLabel: string;
    confirmDanger?: boolean;
    confirmDisabled?: boolean;
    onConfirm: () => void;
    onCancel: () => void;
}) {
    return (
        <div className="modal-overlay" onClick={onCancel}>
            <div className="modal" onClick={(e) => e.stopPropagation()}>
                <div className="modal-header">
                    <h3>{title}</h3>
                    <button className="modal-close" onClick={onCancel} aria-label="Close">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <line x1="18" y1="6" x2="6" y2="18" />
                            <line x1="6" y1="6" x2="18" y2="18" />
                        </svg>
                    </button>
                </div>
                <div style={{ color: 'var(--color-text-secondary)', fontSize: 'var(--text-sm)', marginBottom: 'var(--space-4)' }}>
                    {message}
                </div>
                <div className="modal-footer">
                    <button className="config-btn config-btn-ghost" onClick={onCancel}>Cancel</button>
                    <button
                        className={`config-btn ${confirmDanger ? 'btn-danger' : 'config-btn-primary'}`}
                        onClick={onConfirm}
                        disabled={confirmDisabled}
                    >
                        {confirmLabel}
                    </button>
                </div>
            </div>
        </div>
    );
}

// ─── Main Component ────────────────────────────────────────────────────────────

export function TenantManager() {
    const { user, tenants, refreshUser } = useAuth();

    const ownedTenants = useMemo(
        () => tenants.filter((t) => t.role === 'owner'),
        [tenants],
    );
    const memberTenants = useMemo(
        () => tenants.filter((t) => t.role !== 'owner'),
        [tenants],
    );

    // ── state ──────────────────────────────────────────────────────────────
    const [expandedTenant, setExpandedTenant] = useState<string | null>(null);
    const [members, setMembers] = useState<Record<string, TenantMember[]>>({});
    const [loadingMembers, setLoadingMembers] = useState<Set<string>>(new Set());
    const [membersError, setMembersError] = useState<Record<string, string>>({});
    const [statusMessage, setStatusMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

    // Create Tenant modal
    const [showCreate, setShowCreate] = useState(false);
    const [createId, setCreateId] = useState('');
    const [createDisplayName, setCreateDisplayName] = useState('');
    const [createIdTouched, setCreateIdTouched] = useState(false);
    const [creating, setCreating] = useState(false);
    const createIdError = useMemo(() => validateTenantId(createId), [createId]);

    // Delete Tenant modal
    const [deleteTarget, setDeleteTarget] = useState<TenantSummary | null>(null);
    const [deleteConfirmName, setDeleteConfirmName] = useState('');
    const [deleting, setDeleting] = useState(false);

    // Invite Member modal
    const [inviteTarget, setInviteTarget] = useState<string | null>(null);
    const [inviteEmail, setInviteEmail] = useState('');
    const [inviteRole, setInviteRole] = useState('member');
    const [inviting, setInviting] = useState(false);

    // Remove Member modal
    const [removeTarget, setRemoveTarget] = useState<{
        tenantId: string;
        userId: string;
        email: string;
    } | null>(null);
    const [removing, setRemoving] = useState(false);

    // ── auto-slug from display name ────────────────────────────────────────
    useEffect(() => {
        if (!createIdTouched && createDisplayName) {
            setCreateId(slugify(createDisplayName));
        }
    }, [createDisplayName, createIdTouched]);

    // ── fetch members ──────────────────────────────────────────────────────
    const fetchMembers = useCallback(async (tenantId: string) => {
        setLoadingMembers((prev) => new Set(prev).add(tenantId));
        setMembersError((prev) => {
            const next = { ...prev };
            delete next[tenantId];
            return next;
        });
        try {
            const data = await apiFetch<MembersResponse>(`/api/tenants/${encodeURIComponent(tenantId)}/members`);
            setMembers((prev) => ({ ...prev, [tenantId]: data.members }));
        } catch (err) {
            const msg = err instanceof Error ? err.message : 'Failed to load members';
            setMembersError((prev) => ({ ...prev, [tenantId]: msg }));
        } finally {
            setLoadingMembers((prev) => {
                const next = new Set(prev);
                next.delete(tenantId);
                return next;
            });
        }
    }, []);

    const toggleMembers = useCallback(
        (tenantId: string) => {
            setExpandedTenant((prev) => {
                const next = prev === tenantId ? null : tenantId;
                if (next && !members[tenantId]) {
                    void fetchMembers(tenantId);
                }
                return next;
            });
        },
        [fetchMembers, members],
    );

    // ── create tenant ──────────────────────────────────────────────────────
    const handleCreate = useCallback(async () => {
        const err = validateTenantId(createId);
        if (err) return;
        if (!createDisplayName.trim()) return;

        setCreating(true);
        setStatusMessage(null);
        try {
            await apiFetch('/api/tenants', {
                method: 'POST',
                body: JSON.stringify({ id: createId, display_name: createDisplayName.trim() }),
            });
            setStatusMessage({ type: 'success', text: `Tenant "${createId}" created` });
            setShowCreate(false);
            setCreateId('');
            setCreateDisplayName('');
            setCreateIdTouched(false);
            await refreshUser();
        } catch (err) {
            setStatusMessage({ type: 'error', text: err instanceof Error ? err.message : 'Failed to create tenant' });
        } finally {
            setCreating(false);
        }
    }, [createId, createDisplayName, refreshUser]);

    // ── delete tenant ──────────────────────────────────────────────────────
    const handleDelete = useCallback(async () => {
        if (!deleteTarget || deleteConfirmName !== deleteTarget.id) return;
        setDeleting(true);
        setStatusMessage(null);
        try {
            await apiFetch(`/api/tenants/${encodeURIComponent(deleteTarget.id)}`, { method: 'DELETE' });
            setStatusMessage({ type: 'success', text: `Tenant "${deleteTarget.id}" deleted` });
            setDeleteTarget(null);
            setDeleteConfirmName('');
            setExpandedTenant(null);
            await refreshUser();
        } catch (err) {
            setStatusMessage({ type: 'error', text: err instanceof Error ? err.message : 'Failed to delete tenant' });
        } finally {
            setDeleting(false);
        }
    }, [deleteTarget, deleteConfirmName, refreshUser]);

    // ── invite member ──────────────────────────────────────────────────────
    const handleInvite = useCallback(async () => {
        if (!inviteTarget || !inviteEmail.trim()) return;
        setInviting(true);
        setStatusMessage(null);
        try {
            await apiFetch(`/api/tenants/${encodeURIComponent(inviteTarget)}/members`, {
                method: 'POST',
                body: JSON.stringify({ email: inviteEmail.trim(), role: inviteRole }),
            });
            setStatusMessage({ type: 'success', text: `Invited ${inviteEmail.trim()}` });
            setInviteTarget(null);
            setInviteEmail('');
            setInviteRole('member');
            // Refresh members for this tenant
            if (members[inviteTarget]) {
                await fetchMembers(inviteTarget);
            }
            await refreshUser();
        } catch (err) {
            setStatusMessage({ type: 'error', text: err instanceof Error ? err.message : 'Failed to invite member' });
        } finally {
            setInviting(false);
        }
    }, [inviteTarget, inviteEmail, inviteRole, fetchMembers, members, refreshUser]);

    // ── remove member ──────────────────────────────────────────────────────
    const handleRemove = useCallback(async () => {
        if (!removeTarget) return;
        setRemoving(true);
        setStatusMessage(null);
        try {
            await apiFetch(
                `/api/tenants/${encodeURIComponent(removeTarget.tenantId)}/members/${encodeURIComponent(removeTarget.userId)}`,
                { method: 'DELETE' },
            );
            setStatusMessage({ type: 'success', text: `Removed ${removeTarget.email}` });
            setRemoveTarget(null);
            await fetchMembers(removeTarget.tenantId);
            await refreshUser();
        } catch (err) {
            setStatusMessage({ type: 'error', text: err instanceof Error ? err.message : 'Failed to remove member' });
        } finally {
            setRemoving(false);
        }
    }, [removeTarget, fetchMembers, refreshUser]);

    // ── guard: check last owner ────────────────────────────────────────────
    const isLastOwner = useCallback(
        (tenantId: string, userId: string): boolean => {
            const tenantMembers = members[tenantId] || [];
            const ownerCount = tenantMembers.filter((m) => m.role === 'owner').length;
            const target = tenantMembers.find((m) => m.user_id === userId);
            return ownerCount <= 1 && target?.role === 'owner';
        },
        [members],
    );

    // ── render ─────────────────────────────────────────────────────────────
    return (
        <div className="config-page animate-fadeIn">
            {/* Header */}
            <div className="config-header">
                <div className="config-header-info">
                    <h2>Tenant Manager</h2>
                    <p>Create, manage, and invite members to your tenants</p>
                </div>
                <div className="config-header-actions">
                    <button
                        className="config-btn config-btn-primary"
                        onClick={() => {
                            setCreateId('');
                            setCreateDisplayName('');
                            setCreateIdTouched(false);
                            setShowCreate(true);
                        }}
                    >
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <line x1="12" y1="5" x2="12" y2="19" />
                            <line x1="5" y1="12" x2="19" y2="12" />
                        </svg>
                        Create Tenant
                    </button>
                </div>
            </div>

            {/* Status Message */}
            {statusMessage && (
                <div className={`config-alert ${statusMessage.type === 'error' ? 'config-alert-error' : 'config-alert-success'}`}>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        {statusMessage.type === 'error' ? (
                            <><circle cx="12" cy="12" r="10" /><line x1="15" y1="9" x2="9" y2="15" /><line x1="9" y1="9" x2="15" y2="15" /></>
                        ) : (
                            <><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" /><polyline points="22 4 12 14.01 9 11.01" /></>
                        )}
                    </svg>
                    {statusMessage.text}
                    <button
                        className="config-btn config-btn-ghost"
                        style={{ marginLeft: 'auto', padding: 'var(--space-1) var(--space-3)', fontSize: 'var(--text-xs)' }}
                        onClick={() => setStatusMessage(null)}
                    >
                        Dismiss
                    </button>
                </div>
            )}

            {/* Your Tenants */}
            <section style={{ marginBottom: 'var(--space-10)' }}>
                <h3 style={{ marginBottom: 'var(--space-4)', fontSize: 'var(--text-lg)', fontWeight: 600, color: 'var(--color-text-primary)' }}>
                    Your Tenants
                </h3>
                {ownedTenants.length === 0 ? (
                    <div
                        style={{
                            textAlign: 'center',
                            padding: 'var(--space-10)',
                            color: 'var(--color-text-tertiary)',
                            background: 'var(--color-bg-glass)',
                            backdropFilter: 'blur(20px)',
                            border: '1px solid var(--color-border)',
                            borderRadius: 'var(--radius-xl)',
                        }}
                    >
                        <p style={{ marginBottom: 'var(--space-4)' }}>You don't own any tenants yet.</p>
                        <button
                            className="config-btn config-btn-primary"
                            onClick={() => {
                                setCreateId('');
                                setCreateDisplayName('');
                                setCreateIdTouched(false);
                                setShowCreate(true);
                            }}
                        >
                            Create your first tenant
                        </button>
                    </div>
                ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                        {ownedTenants.map((tenant) => {
                            const isExpanded = expandedTenant === tenant.id;
                            const tenantMembers = members[tenant.id] || [];
                            const isLoadingMembers = loadingMembers.has(tenant.id);
                            const memberError = membersError[tenant.id];

                            return (
                                <div
                                    key={tenant.id}
                                    style={{
                                        background: 'var(--color-bg-glass)',
                                        backdropFilter: 'blur(20px)',
                                        border: `1px solid ${isExpanded ? 'var(--color-accent-primary)' : 'var(--color-border)'}`,
                                        borderRadius: 'var(--radius-xl)',
                                        overflow: 'hidden',
                                        transition: 'border-color var(--transition-fast)',
                                    }}
                                >
                                    {/* Tenant header row */}
                                    <div
                                        style={{
                                            display: 'flex',
                                            alignItems: 'center',
                                            justifyContent: 'space-between',
                                            padding: 'var(--space-5) var(--space-6)',
                                            gap: 'var(--space-4)',
                                        }}
                                    >
                                        <div style={{ flex: 1, minWidth: 0 }}>
                                            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                                                <span style={{ fontWeight: 600, fontSize: 'var(--text-base)', color: 'var(--color-text-primary)' }}>
                                                    {tenant.display_name}
                                                </span>
                                                <code
                                                    style={{
                                                        fontSize: 'var(--text-xs)',
                                                        background: 'var(--color-bg-tertiary)',
                                                        padding: 'var(--space-1) var(--space-2)',
                                                        borderRadius: 'var(--radius-sm)',
                                                        color: 'var(--color-text-tertiary)',
                                                    }}
                                                >
                                                    {tenant.id}
                                                </code>
                                                <span className="badge badge-purple">Owner</span>
                                            </div>
                                        </div>
                                        <div style={{ display: 'flex', gap: 'var(--space-2)', flexShrink: 0 }}>
                                            <button
                                                className="config-btn config-btn-ghost"
                                                onClick={() => toggleMembers(tenant.id)}
                                            >
                                                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                                    <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" />
                                                    <circle cx="9" cy="7" r="4" />
                                                    <path d="M23 21v-2a4 4 0 0 0-3-3.87" />
                                                    <path d="M16 3.13a4 4 0 0 1 0 7.75" />
                                                </svg>
                                                {isExpanded ? 'Hide Members' : 'Manage Members'}
                                            </button>
                                            <button
                                                className="btn btn-danger btn-sm"
                                                onClick={() => {
                                                    setDeleteTarget(tenant);
                                                    setDeleteConfirmName('');
                                                }}
                                            >
                                                Delete
                                            </button>
                                        </div>
                                    </div>

                                    {/* Expanded members panel */}
                                    {isExpanded && (
                                        <div
                                            style={{
                                                borderTop: '1px solid var(--color-border)',
                                                padding: 'var(--space-5) var(--space-6)',
                                                background: 'var(--color-bg-secondary)',
                                            }}
                                        >
                                            <div
                                                style={{
                                                    display: 'flex',
                                                    justifyContent: 'space-between',
                                                    alignItems: 'center',
                                                    marginBottom: 'var(--space-4)',
                                                }}
                                            >
                                                <h4
                                                    style={{
                                                        fontSize: 'var(--text-sm)',
                                                        fontWeight: 600,
                                                        color: 'var(--color-text-secondary)',
                                                        textTransform: 'uppercase',
                                                        letterSpacing: '0.05em',
                                                    }}
                                                >
                                                    Members ({tenantMembers.length})
                                                </h4>
                                                <button
                                                    className="config-btn config-btn-primary"
                                                    style={{ padding: 'var(--space-2) var(--space-4)', fontSize: 'var(--text-xs)' }}
                                                    onClick={() => {
                                                        setInviteTarget(tenant.id);
                                                        setInviteEmail('');
                                                        setInviteRole('member');
                                                    }}
                                                >
                                                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                                        <line x1="12" y1="5" x2="12" y2="19" />
                                                        <line x1="5" y1="12" x2="19" y2="12" />
                                                    </svg>
                                                    Invite Member
                                                </button>
                                            </div>

                                            {isLoadingMembers ? (
                                                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', padding: 'var(--space-4)', color: 'var(--color-text-tertiary)' }}>
                                                    <div className="spinner" style={{ width: 16, height: 16 }} />
                                                    Loading members...
                                                </div>
                                            ) : memberError ? (
                                                <div className="error-message">{memberError}</div>
                                            ) : tenantMembers.length === 0 ? (
                                                <p style={{ color: 'var(--color-text-tertiary)', fontSize: 'var(--text-sm)', padding: 'var(--space-4) 0' }}>
                                                    No members found. Invite someone to get started.
                                                </p>
                                            ) : (
                                                <div className="table-container">
                                                    <table className="table">
                                                        <thead>
                                                            <tr>
                                                                <th>Email</th>
                                                                <th>Display Name</th>
                                                                <th>Role</th>
                                                                <th style={{ width: 100 }}>Actions</th>
                                                            </tr>
                                                        </thead>
                                                        <tbody>
                                                            {tenantMembers.map((member) => {
                                                                const isLast = isLastOwner(tenant.id, member.user_id);
                                                                const isCurrentUser = member.user_id === user?.id;
                                                                return (
                                                                    <tr key={member.user_id}>
                                                                        <td>
                                                                            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                                                                                {member.email}
                                                                            </span>
                                                                            {isCurrentUser && (
                                                                                <span
                                                                                    style={{
                                                                                        marginLeft: 'var(--space-2)',
                                                                                        fontSize: 'var(--text-xs)',
                                                                                        color: 'var(--color-text-tertiary)',
                                                                                    }}
                                                                                >
                                                                                    (you)
                                                                                </span>
                                                                            )}
                                                                        </td>
                                                                        <td style={{ color: 'var(--color-text-secondary)' }}>
                                                                            {member.display_name || '—'}
                                                                        </td>
                                                                        <td>
                                                                            <span className={`badge ${member.role === 'owner' ? 'badge-purple' : 'badge-info'}`}>
                                                                                {member.role}
                                                                            </span>
                                                                        </td>
                                                                        <td>
                                                                            <button
                                                                                className="btn btn-danger btn-sm"
                                                                                disabled={isLast}
                                                                                title={isLast ? 'Cannot remove the last owner' : `Remove ${member.email}`}
                                                                                onClick={() =>
                                                                                    setRemoveTarget({
                                                                                        tenantId: tenant.id,
                                                                                        userId: member.user_id,
                                                                                        email: member.email,
                                                                                    })
                                                                                }
                                                                            >
                                                                                Remove
                                                                            </button>
                                                                        </td>
                                                                    </tr>
                                                                );
                                                            })}
                                                        </tbody>
                                                    </table>
                                                </div>
                                            )}
                                        </div>
                                    )}
                                </div>
                            );
                        })}
                    </div>
                )}
            </section>

            {/* Member Of */}
            {memberTenants.length > 0 && (
                <section>
                    <h3 style={{ marginBottom: 'var(--space-4)', fontSize: 'var(--text-lg)', fontWeight: 600, color: 'var(--color-text-primary)' }}>
                        Member Of
                    </h3>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
                        {memberTenants.map((tenant) => (
                            <div
                                key={tenant.id}
                                style={{
                                    display: 'flex',
                                    alignItems: 'center',
                                    justifyContent: 'space-between',
                                    padding: 'var(--space-4) var(--space-5)',
                                    background: 'var(--color-bg-glass)',
                                    backdropFilter: 'blur(20px)',
                                    border: '1px solid var(--color-border)',
                                    borderRadius: 'var(--radius-lg)',
                                    gap: 'var(--space-4)',
                                }}
                            >
                                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', minWidth: 0 }}>
                                    <span style={{ fontWeight: 500, color: 'var(--color-text-primary)', fontSize: 'var(--text-sm)' }}>
                                        {tenant.display_name}
                                    </span>
                                    <code
                                        style={{
                                            fontSize: 'var(--text-xs)',
                                            background: 'var(--color-bg-tertiary)',
                                            padding: 'var(--space-1) var(--space-2)',
                                            borderRadius: 'var(--radius-sm)',
                                            color: 'var(--color-text-tertiary)',
                                        }}
                                    >
                                        {tenant.id}
                                    </code>
                                </div>
                                <span className={`badge ${tenant.role === 'admin' ? 'badge-warning' : 'badge-info'}`}>
                                    {tenant.role}
                                </span>
                            </div>
                        ))}
                    </div>
                </section>
            )}

            {/* ── Create Tenant Modal ─────────────────────────────────────── */}
            {showCreate && (
                <div className="modal-overlay" onClick={() => setShowCreate(false)}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Create Tenant</h3>
                            <button className="modal-close" onClick={() => setShowCreate(false)} aria-label="Close">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                    <line x1="18" y1="6" x2="6" y2="18" />
                                    <line x1="6" y1="6" x2="18" y2="18" />
                                </svg>
                            </button>
                        </div>

                        <div className="form-group">
                            <label className="form-label" htmlFor="tenant-display-name">Display Name</label>
                            <input
                                id="tenant-display-name"
                                className="form-input"
                                type="text"
                                value={createDisplayName}
                                onChange={(e) => setCreateDisplayName(e.target.value)}
                                placeholder="My Organization"
                                autoFocus
                            />
                        </div>

                        <div className="form-group">
                            <label className="form-label" htmlFor="tenant-id">
                                Tenant ID
                                <span style={{ fontWeight: 400, color: 'var(--color-text-tertiary)', marginLeft: 'var(--space-2)' }}>
                                    (auto-generated from name)
                                </span>
                            </label>
                            <input
                                id="tenant-id"
                                className="form-input"
                                type="text"
                                value={createId}
                                onChange={(e) => {
                                    setCreateId(e.target.value.toLowerCase());
                                    setCreateIdTouched(true);
                                }}
                                placeholder="my-org"
                                style={createId && createIdError ? { borderColor: 'var(--color-error)' } : undefined}
                            />
                            {createId && createIdError ? (
                                <p style={{ color: 'var(--color-error)', fontSize: 'var(--text-xs)', marginTop: 'var(--space-1)' }}>
                                    {createIdError}
                                </p>
                            ) : (
                                <p style={{ color: 'var(--color-text-tertiary)', fontSize: 'var(--text-xs)', marginTop: 'var(--space-1)' }}>
                                    Lowercase letters, numbers, hyphens. {TENANT_ID_MIN}-{TENANT_ID_MAX} characters. Cannot start/end with hyphen.
                                </p>
                            )}
                        </div>

                        <div className="modal-footer">
                            <button className="config-btn config-btn-ghost" onClick={() => setShowCreate(false)}>Cancel</button>
                            <button
                                className="config-btn config-btn-primary"
                                disabled={creating || !createId || !createDisplayName.trim() || !!validateTenantId(createId)}
                                onClick={handleCreate}
                            >
                                {creating ? (
                                    <>
                                        <span className="spinner" style={{ width: 14, height: 14 }} />
                                        Creating...
                                    </>
                                ) : (
                                    'Create Tenant'
                                )}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {/* ── Delete Tenant Modal ─────────────────────────────────────── */}
            {deleteTarget && (
                <div className="modal-overlay" onClick={() => setDeleteTarget(null)}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Delete Tenant</h3>
                            <button className="modal-close" onClick={() => setDeleteTarget(null)} aria-label="Close">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                    <line x1="18" y1="6" x2="6" y2="18" />
                                    <line x1="6" y1="6" x2="18" y2="18" />
                                </svg>
                            </button>
                        </div>

                        <div style={{ marginBottom: 'var(--space-4)' }}>
                            <div
                                style={{
                                    padding: 'var(--space-4)',
                                    background: 'rgba(239, 68, 68, 0.08)',
                                    border: '1px solid rgba(239, 68, 68, 0.25)',
                                    borderRadius: 'var(--radius-lg)',
                                    marginBottom: 'var(--space-4)',
                                }}
                            >
                                <p style={{ color: 'var(--color-error)', fontSize: 'var(--text-sm)', fontWeight: 500 }}>
                                    This action cannot be undone. All data associated with this tenant will be permanently deleted.
                                </p>
                            </div>

                            <p style={{ color: 'var(--color-text-secondary)', fontSize: 'var(--text-sm)', marginBottom: 'var(--space-3)' }}>
                                To confirm, type the tenant ID <strong style={{ color: 'var(--color-text-primary)' }}>{deleteTarget.id}</strong> below:
                            </p>

                            <input
                                className="form-input"
                                type="text"
                                value={deleteConfirmName}
                                onChange={(e) => setDeleteConfirmName(e.target.value)}
                                placeholder={deleteTarget.id}
                                autoFocus
                            />
                        </div>

                        <div className="modal-footer">
                            <button className="config-btn config-btn-ghost" onClick={() => setDeleteTarget(null)}>Cancel</button>
                            <button
                                className="btn btn-danger"
                                disabled={deleting || deleteConfirmName !== deleteTarget.id}
                                onClick={handleDelete}
                            >
                                {deleting ? (
                                    <>
                                        <span className="spinner" style={{ width: 14, height: 14 }} />
                                        Deleting...
                                    </>
                                ) : (
                                    'Delete Tenant'
                                )}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {/* ── Invite Member Modal ─────────────────────────────────────── */}
            {inviteTarget && (
                <div className="modal-overlay" onClick={() => setInviteTarget(null)}>
                    <div className="modal" onClick={(e) => e.stopPropagation()}>
                        <div className="modal-header">
                            <h3>Invite Member</h3>
                            <button className="modal-close" onClick={() => setInviteTarget(null)} aria-label="Close">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                    <line x1="18" y1="6" x2="6" y2="18" />
                                    <line x1="6" y1="6" x2="18" y2="18" />
                                </svg>
                            </button>
                        </div>

                        <div className="form-group">
                            <label className="form-label" htmlFor="invite-email">Email Address</label>
                            <input
                                id="invite-email"
                                className="form-input"
                                type="email"
                                value={inviteEmail}
                                onChange={(e) => setInviteEmail(e.target.value)}
                                placeholder="user@example.com"
                                autoFocus
                            />
                        </div>

                        <div className="form-group">
                            <label className="form-label" htmlFor="invite-role">Role</label>
                            <select
                                id="invite-role"
                                className="form-select"
                                value={inviteRole}
                                onChange={(e) => setInviteRole(e.target.value)}
                            >
                                <option value="member">Member</option>
                                <option value="owner">Owner</option>
                            </select>
                        </div>

                        <div className="modal-footer">
                            <button className="config-btn config-btn-ghost" onClick={() => setInviteTarget(null)}>Cancel</button>
                            <button
                                className="config-btn config-btn-primary"
                                disabled={inviting || !inviteEmail.trim()}
                                onClick={handleInvite}
                            >
                                {inviting ? (
                                    <>
                                        <span className="spinner" style={{ width: 14, height: 14 }} />
                                        Inviting...
                                    </>
                                ) : (
                                    'Send Invite'
                                )}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {/* ── Remove Member Modal ─────────────────────────────────────── */}
            {removeTarget && (
                <ConfirmModal
                    title="Remove Member"
                    message={
                        isLastOwner(removeTarget.tenantId, removeTarget.userId) ? (
                            <span style={{ color: 'var(--color-warning)' }}>
                                Cannot remove the last owner of the tenant. Promote another member to owner first.
                            </span>
                        ) : (
                            <>
                                Are you sure you want to remove <strong style={{ color: 'var(--color-text-primary)' }}>{removeTarget.email}</strong> from this tenant?
                            </>
                        )
                    }
                    confirmLabel="Remove Member"
                    confirmDanger
                    confirmDisabled={removing || isLastOwner(removeTarget.tenantId, removeTarget.userId)}
                    onConfirm={handleRemove}
                    onCancel={() => setRemoveTarget(null)}
                />
            )}
        </div>
    );
}
