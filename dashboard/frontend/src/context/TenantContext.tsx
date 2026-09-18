import type { ReactNode } from 'react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
    type DashboardSession,
    DEFAULT_SUBJECT_ID,
    requestSession,
    tenantFromSession,
    sessionPersistenceMessage,
} from './tenantHelpers';
import { TenantContext, type TenantContextValue } from './useTenant';
import { useAuth } from './AuthContext';

function tenantGeneration(userId: string | null, tenantIds: string[]): string {
    return `${userId ?? ''}:${tenantIds.join('\u0000')}`;
}

export function TenantProvider({ children }: { children: ReactNode }) {
    const { user, tenants } = useAuth();
    const userId = user?.id ?? null;
    const tenantIds = useMemo(() => tenants.map((tenant) => tenant.id), [tenants]);
    const generation = useMemo(() => tenantGeneration(userId, tenantIds), [tenantIds, userId]);
    const firstAllowedTenantId = tenantIds[0] ?? '';
    const [tenantId, setTenantIdState] = useState(firstAllowedTenantId);
    const [subjectId, setSubjectId] = useState(userId ?? DEFAULT_SUBJECT_ID);
    const [session, setSession] = useState<DashboardSession | null>(null);
    const [loading, setLoading] = useState(true);
    const [isReady, setIsReady] = useState(false);
    const [readyUserId, setReadyUserId] = useState<string | null>(null);
    const [error, setError] = useState<string | null>(null);
    const generationRef = useRef(generation);
    const refreshRequestRef = useRef(0);
    const latestSelectionRef = useRef<string | null>(null);
    const patchQueueRef = useRef(Promise.resolve());

    useLayoutEffect(() => {
        generationRef.current = generation;
        latestSelectionRef.current = null;
        refreshRequestRef.current += 1;
    }, [generation]);

    const applySessionState = useCallback((nextSession: DashboardSession | null, fallbackTenantId: string, fallbackSubjectId: string) => {
        setSession(nextSession);
        if (nextSession) {
            const sessionTenant = tenantFromSession(nextSession);
            const allowedTenant = tenantIds.includes(sessionTenant) ? sessionTenant : fallbackTenantId;
            setTenantIdState(allowedTenant);
            setSubjectId(nextSession.subject_id);
            setError(sessionPersistenceMessage(nextSession));
            return;
        }
        setTenantIdState(fallbackTenantId);
        setSubjectId(fallbackSubjectId);
        setError(null);
    }, [tenantIds]);

    const refreshSession = useCallback(async () => {
        const requestGeneration = generation;
        const requestId = refreshRequestRef.current + 1;
        refreshRequestRef.current = requestId;
        setLoading(true);
        setIsReady(false);
        setError(null);
        try {
            const payload = await requestSession('/session/current');
            if (generationRef.current !== requestGeneration || refreshRequestRef.current !== requestId) return;
            applySessionState(payload.session, firstAllowedTenantId, userId ?? DEFAULT_SUBJECT_ID);
        } catch (err) {
            if (generationRef.current !== requestGeneration || refreshRequestRef.current !== requestId) return;
            const message = err instanceof Error ? err.message : 'Failed to load dashboard session';
            setSession(null);
            setTenantIdState(firstAllowedTenantId);
            setSubjectId(userId ?? DEFAULT_SUBJECT_ID);
            setError(message);
        }
        if (generationRef.current !== requestGeneration || refreshRequestRef.current !== requestId) return;
        setLoading(false);
        setReadyUserId(userId);
        setIsReady(true);
    }, [applySessionState, firstAllowedTenantId, generation, userId]);

    useEffect(() => {
        void Promise.resolve().then(refreshSession);
    }, [refreshSession]);

    const markReady = useCallback(() => {
        setLoading(false);
        setReadyUserId(userId);
        setIsReady(true);
    }, [userId]);

    const persistLatestSelection = useCallback(async (requestGeneration: string) => {
        while (generationRef.current === requestGeneration) {
            const requestedTenantId = latestSelectionRef.current;
            if (!requestedTenantId) return;
            try {
                const payload = await requestSession('/session/current', {
                    method: 'PATCH',
                    body: JSON.stringify({ state: { current_tenant: requestedTenantId } }),
                });
                if (generationRef.current !== requestGeneration) return;
                const persistedTenantId = tenantFromSession(payload.session);
                if (latestSelectionRef.current !== requestedTenantId) continue;
                if (persistedTenantId !== requestedTenantId) {
                    setError(`Tenant ${requestedTenantId} was not persisted for this session.`);
                    markReady();
                    return;
                }
                latestSelectionRef.current = null;
                setSession(payload.session);
                setTenantIdState(persistedTenantId);
                setSubjectId(payload.session?.subject_id || userId || DEFAULT_SUBJECT_ID);
                setError(sessionPersistenceMessage(payload.session));
                markReady();
                return;
            } catch (err) {
                if (generationRef.current !== requestGeneration) return;
                if (latestSelectionRef.current === requestedTenantId) {
                    const message = err instanceof Error ? err.message : 'Failed to update dashboard session';
                    setError(message);
                    markReady();
                    return;
                }
            }
        }
    }, [markReady, userId]);

    const setTenantId = useCallback(async (nextTenantId: string) => {
        const cleanTenantId = nextTenantId.trim() || firstAllowedTenantId;
        refreshRequestRef.current += 1;
        if (!cleanTenantId) {
            latestSelectionRef.current = null;
            setTenantIdState('');
            setSession(null);
            setError('No tenant membership is available for this user.');
            markReady();
            return;
        }
        if (!tenantIds.includes(cleanTenantId)) {
            setError(`Tenant ${cleanTenantId} is not available for this user.`);
            markReady();
            return;
        }
        const requestGeneration = generation;
        latestSelectionRef.current = cleanTenantId;
        setTenantIdState(cleanTenantId);
        setError(null);
        patchQueueRef.current = patchQueueRef.current.then(
            () => persistLatestSelection(requestGeneration),
            () => persistLatestSelection(requestGeneration),
        );
        await patchQueueRef.current;
    }, [firstAllowedTenantId, generation, markReady, persistLatestSelection, tenantIds]);

    const persistenceMessage = sessionPersistenceMessage(session);
    const tenantIsAllowed = !tenantId || tenantIds.includes(tenantId);
    const effectiveIsReady = isReady && readyUserId === userId && tenantIsAllowed;
    const value = useMemo<TenantContextValue>(() => ({
        tenantId,
        subjectId,
        session,
        loading,
        isReady: effectiveIsReady,
        error,
        persistenceDegraded: persistenceMessage !== null,
        persistenceMessage,
        setTenantId,
        refreshSession,
    }), [effectiveIsReady, error, loading, persistenceMessage, refreshSession, session, setTenantId, subjectId, tenantId]);

    return <TenantContext.Provider value={value}>{children}</TenantContext.Provider>;
}
