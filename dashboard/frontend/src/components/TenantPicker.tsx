import { useId, useState } from 'react';
import type { TenantSummary } from '../types';

interface TenantPickerProps {
    tenants: TenantSummary[];
    isLoading?: boolean;
    error?: string | null;
    onTenantSelected: (tenantId: string) => Promise<void>;
    onCreateTenant?: () => void;
}

const ROLE_LABELS: Record<string, string> = {
    owner: 'Owner',
    admin: 'Admin',
    member: 'Member',
};

export function TenantPicker({ tenants, isLoading, error, onTenantSelected, onCreateTenant }: TenantPickerProps) {
    const headingId = useId();
    const [pendingId, setPendingId] = useState<string | null>(null);

    const handleSelect = async (tenantId: string) => {
        if (pendingId) return;
        setPendingId(tenantId);
        try {
            await onTenantSelected(tenantId);
        } finally {
            setPendingId(null);
        }
    };

    const renderInitials = (name: string): string => {
        const parts = name.trim().split(/\s+/);
        if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
        return name.slice(0, 2).toUpperCase();
    };

    const roleClass = (role: string): string => {
        const key = role.toLowerCase();
        if (key === 'owner') return 'tenant-card-role owner';
        if (key === 'admin') return 'tenant-card-role admin';
        return 'tenant-card-role member';
    };

    if (isLoading) {
        return (
            <div className="tenant-picker">
                <div className="tenant-picker-loading">
                    <div className="spinner" style={{ width: 40, height: 40, borderWidth: 4 }} />
                    <span>Loading your tenants...</span>
                </div>
            </div>
        );
    }

    return (
        <div className="tenant-picker" role="region" aria-labelledby={headingId}>
            <div className="tenant-picker-header">
                <h2 id={headingId}>Select a Workspace</h2>
                <p>
                    Choose a tenant to get started. You can switch workspaces later from
                    the top bar.
                </p>
            </div>

            {error && (
                <div className="tenant-picker-error" role="alert">
                    <svg
                        width="18"
                        height="18"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        aria-hidden="true"
                    >
                        <circle cx="12" cy="12" r="10" />
                        <line x1="12" y1="8" x2="12" y2="12" />
                        <line x1="12" y1="16" x2="12.01" y2="16" />
                    </svg>
                    {error}
                </div>
            )}

            {tenants.length === 0 && !error ? (
                <div className="tenant-picker-empty">
                    <svg
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.5"
                        aria-hidden="true"
                    >
                        <path d="M3 9l9-7 9 7v11a2 2 0 01-2 2H5a2 2 0 01-2-2z" />
                        <polyline points="9 22 9 12 15 12 15 22" />
                    </svg>
                    <p>No tenants available for your account.</p>
                    <p
                        style={{
                            fontSize: 'var(--text-sm)',
                            color: 'var(--color-text-tertiary)',
                            marginTop: 'var(--space-2)',
                        }}
                    >
                        Contact an administrator to be added to a workspace.
                    </p>
                </div>
            ) : (
                <div className="tenant-picker-grid">
                    {tenants.map((tenant) => (
                        <div
                            key={tenant.id}
                            className="tenant-card"
                            onClick={() => handleSelect(tenant.id)}
                            role="button"
                            tabIndex={0}
                            onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                    e.preventDefault();
                                    handleSelect(tenant.id);
                                }
                            }}
                            aria-disabled={pendingId === tenant.id}
                            aria-label={`Select tenant ${tenant.display_name}`}
                        >
                            <div className="tenant-card-icon" aria-hidden="true">
                                {renderInitials(tenant.display_name)}
                            </div>
                            <div className="tenant-card-body">
                                <span className="tenant-card-name">{tenant.display_name}</span>
                                <span className="tenant-card-id">{tenant.id}</span>
                            </div>
                            <div className="tenant-card-footer">
                                <span className={roleClass(tenant.role)}>
                                    {ROLE_LABELS[tenant.role.toLowerCase()] || tenant.role}
                                </span>
                                <svg
                                    className="tenant-card-arrow"
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="currentColor"
                                    strokeWidth="2"
                                    aria-hidden="true"
                                >
                                    <line x1="5" y1="12" x2="19" y2="12" />
                                    <polyline points="12 5 19 12 12 19" />
                                </svg>
                            </div>
                            {pendingId === tenant.id && (
                                <div
                                    style={{
                                        position: 'absolute',
                                        inset: 0,
                                        borderRadius: 'var(--radius-xl)',
                                        background: 'rgba(10, 10, 15, 0.5)',
                                        display: 'flex',
                                        alignItems: 'center',
                                        justifyContent: 'center',
                                    }}
                                >
                                    <div
                                        className="spinner"
                                        style={{ width: 24, height: 24, borderWidth: 3 }}
                                    />
                                </div>
                            )}
                        </div>
                    ))}
                    <div
                        className="tenant-card tenant-card-create"
                        role="button"
                        tabIndex={0}
                        onClick={() => onCreateTenant?.()}
                        onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                                e.preventDefault();
                                onCreateTenant?.();
                            }
                        }}
                        aria-label="Create a new tenant"
                    >
                        <div className="tenant-card-create-icon" aria-hidden="true">
                            <svg
                                width="20"
                                height="20"
                                viewBox="0 0 24 24"
                                fill="none"
                                stroke="currentColor"
                                strokeWidth="2"
                            >
                                <line x1="12" y1="5" x2="12" y2="19" />
                                <line x1="5" y1="12" x2="19" y2="12" />
                            </svg>
                        </div>
                        <span className="tenant-card-create-label">Create New Tenant</span>
                    </div>
                </div>
            )}
        </div>
    );
}
