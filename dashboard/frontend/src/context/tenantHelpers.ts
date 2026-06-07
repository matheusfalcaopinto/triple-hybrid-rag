export const DEFAULT_TENANT_ID = 'default';
export const DEFAULT_SUBJECT_ID = 'dashboard-user';

export interface DashboardSession {
    session_id: string;
    tenant_id: string;
    subject_id: string;
    state: Record<string, unknown>;
    metadata: Record<string, unknown>;
    last_trace_id: string | null;
    expires_at: string | null;
    created_at: string;
    updated_at: string;
}

export interface SessionEnvelope {
    session: DashboardSession | null;
}

export const getApiBase = (): string => {
    if (import.meta.env.DEV) {
        return '/api';
    }
    const hostname = window.location.hostname;
    return `https://${hostname}:8009/api`;
};

export async function requestSession(
    endpoint: string,
    options: RequestInit = {},
): Promise<SessionEnvelope> {
    const { headers: extraHeaders, ...restOptions } = options;
    const response = await fetch(`${getApiBase()}${endpoint}`, {
        ...restOptions,
        credentials: 'include',
        headers: {
            'Content-Type': 'application/json',
            ...(extraHeaders as Record<string, string>),
        },
    });
    if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        const detail = typeof payload.detail === 'string' ? payload.detail : `HTTP ${response.status}`;
        throw new Error(detail);
    }
    return response.json();
}

export function tenantFromSession(session: DashboardSession | null): string {
    const currentTenant = session?.state.current_tenant;
    if (typeof currentTenant === 'string' && currentTenant.trim()) {
        return currentTenant.trim();
    }
    return session?.tenant_id || DEFAULT_TENANT_ID;
}

export function sessionPersistenceMessage(session: DashboardSession | null): string | null {
    if (session?.metadata.persistence_degraded === true || session?.metadata.persistence === 'memory') {
        return 'Session persistence is degraded; reload persistence is not guaranteed.';
    }
    return null;
}
