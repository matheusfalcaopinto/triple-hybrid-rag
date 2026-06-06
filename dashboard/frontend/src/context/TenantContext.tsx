import type { ReactNode } from 'react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
    type DashboardSession,
    DEFAULT_TENANT_ID,
    DEFAULT_SUBJECT_ID,
    requestSession,
    tenantFromSession,
    sessionPersistenceMessage,
} from './tenantHelpers';
import { TenantContext, type TenantContextValue } from './useTenant';

export function TenantProvider({ children }: { children: ReactNode }) {
    const initialized = useRef(false);
    const [tenantId, setTenantIdState] = useState(DEFAULT_TENANT_ID);
    const [subjectId, setSubjectId] = useState(DEFAULT_SUBJECT_ID);
    const [session, setSession] = useState<DashboardSession | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const createSession = useCallback(async (nextTenantId: string, nextSubjectId: string) => {
        const payload = await requestSession('/sessions', {
            method: 'POST',
            body: JSON.stringify({
                tenant_id: nextTenantId,
                subject_id: nextSubjectId,
                state: { current_tenant: nextTenantId },
                metadata: { source: 'dashboard' },
            }),
        });
        setSession(payload.session);
        setTenantIdState(tenantFromSession(payload.session));
        setSubjectId(payload.session?.subject_id || nextSubjectId);
        setError(sessionPersistenceMessage(payload.session));
    }, []);

    const refreshSession = useCallback(async () => {
        setLoading(true);
        setError(null);
        try {
            const payload = await requestSession('/session/current');
            if (payload.session) {
                setSession(payload.session);
                setTenantIdState(tenantFromSession(payload.session));
                setSubjectId(payload.session.subject_id);
                setError(sessionPersistenceMessage(payload.session));
                return;
            }
            await createSession(DEFAULT_TENANT_ID, DEFAULT_SUBJECT_ID);
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Failed to load dashboard session';
            setError(message);
        } finally {
            setLoading(false);
        }
    }, [createSession]);

    useEffect(() => {
        if (initialized.current) return;
        initialized.current = true;
        void Promise.resolve().then(refreshSession);
    }, [refreshSession]);

    const setTenantId = useCallback(async (nextTenantId: string) => {
        const cleanTenantId = nextTenantId.trim() || DEFAULT_TENANT_ID;
        setTenantIdState(cleanTenantId);
        setError(null);
        try {
            if (!session) {
                await createSession(cleanTenantId, subjectId);
                return;
            }
            const payload = await requestSession(`/sessions/${session.session_id}`, {
                method: 'PATCH',
                headers: { 'X-Tenant-ID': session.tenant_id },
                body: JSON.stringify({ state: { current_tenant: cleanTenantId } }),
            });
            setSession(payload.session);
            setTenantIdState(tenantFromSession(payload.session));
            setError(sessionPersistenceMessage(payload.session));
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Failed to update dashboard session';
            setError(message);
        }
    }, [createSession, session, subjectId]);

    const persistenceMessage = sessionPersistenceMessage(session);
    const value = useMemo<TenantContextValue>(() => ({
        tenantId,
        subjectId,
        session,
        loading,
        error,
        persistenceDegraded: persistenceMessage !== null,
        persistenceMessage,
        setTenantId,
        refreshSession,
    }), [error, loading, persistenceMessage, refreshSession, session, setTenantId, subjectId, tenantId]);

    return <TenantContext.Provider value={value}>{children}</TenantContext.Provider>;
}
