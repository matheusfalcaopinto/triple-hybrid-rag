/* eslint-disable react-refresh/only-export-components */
import type { ReactNode } from 'react';
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import type { LoginResponse, TenantSummary, UserPublic, UserWithTenants } from '../types';
import { getApiBase } from './tenantHelpers';

export interface AuthContextValue {
    user: UserPublic | null;
    tenants: TenantSummary[];
    isLoading: boolean;
    error: string | null;
    login: (email: string, password: string) => Promise<void>;
    logout: () => Promise<void>;
    refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth(): AuthContextValue {
    const value = useContext(AuthContext);
    if (value === null) {
        throw new Error('useAuth must be used within AuthProvider');
    }
    return value;
}

export function AuthProvider({ children }: { children: ReactNode }) {
    const initialized = useRef(false);
    const [user, setUser] = useState<UserPublic | null>(null);
    const [tenants, setTenants] = useState<TenantSummary[]>([]);
    const [isLoading, setIsLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const readRevisionRef = useRef(0);
    const mutationRevisionRef = useRef(0);
    const pendingMutationsRef = useRef(0);
    const authQueueRef = useRef(Promise.resolve());

    const commitAuthenticatedUser = useCallback((nextUser: UserPublic, nextTenants: TenantSummary[]) => {
        setUser(nextUser);
        setTenants(nextTenants);
    }, []);

    const refreshUser = useCallback(async () => {
        const revision = readRevisionRef.current + 1;
        const mutationRevision = mutationRevisionRef.current;
        const mutationPending = pendingMutationsRef.current > 0;
        readRevisionRef.current = revision;
        setIsLoading(true);
        setError(null);
        try {
            const response = await fetch(`${getApiBase()}/auth/me`, {
                credentials: 'include',
            });
            if (readRevisionRef.current !== revision || mutationRevisionRef.current !== mutationRevision || mutationPending) return;
            if (!response.ok) {
                if (response.status === 401) {
                    setUser(null);
                    setTenants([]);
                } else {
                    throw new Error('Connection failed');
                }
            } else {
                const data: UserWithTenants = await response.json();
                if (readRevisionRef.current !== revision || mutationRevisionRef.current !== mutationRevision || mutationPending) return;
                commitAuthenticatedUser({
                    id: data.id,
                    email: data.email,
                    display_name: data.display_name,
                    is_admin: data.is_admin,
                    created_at: data.created_at,
                }, data.tenants);
            }
        } catch (err) {
            if (readRevisionRef.current !== revision || mutationRevisionRef.current !== mutationRevision || mutationPending) return;
            console.error('AuthContext refreshUser failed:', err);
            setUser(null);
            setTenants([]);
        }
        if (readRevisionRef.current !== revision || mutationRevisionRef.current !== mutationRevision || mutationPending) return;
        setIsLoading(false);
    }, [commitAuthenticatedUser]);

    const login = useCallback(async (email: string, password: string) => {
        mutationRevisionRef.current += 1;
        readRevisionRef.current += 1;
        pendingMutationsRef.current += 1;
        const mutationRevision = mutationRevisionRef.current;
        const runLogin = async () => {
            let handledError: Error | null = null;
            try {
                if (mutationRevisionRef.current !== mutationRevision) return;
                setError(null);
                const response = await fetch(`${getApiBase()}/auth/login`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    credentials: 'include',
                    body: JSON.stringify({ email, password }),
                });

                if (mutationRevisionRef.current !== mutationRevision) return;
                if (!response.ok) {
                    if (response.status === 401) {
                        const body = await response.json().catch(() => ({}));
                        if (mutationRevisionRef.current !== mutationRevision) return;
                        const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                        const message = detail || 'Invalid email or password';
                        handledError = new Error(message);
                        setError(message);
                        setIsLoading(false);
                        throw handledError;
                    }
                    handledError = new Error('Connection failed');
                    setError('Connection failed');
                    setIsLoading(false);
                    throw handledError;
                }

                const data: LoginResponse = await response.json();
                if (mutationRevisionRef.current !== mutationRevision) return;
                commitAuthenticatedUser(data.user, data.tenants);
                setIsLoading(false);
            } catch {
                if (mutationRevisionRef.current !== mutationRevision) return;
                if (handledError !== null) throw handledError;
                setError('Connection failed');
                setIsLoading(false);
                throw new Error('Connection failed');
            } finally {
                pendingMutationsRef.current = Math.max(0, pendingMutationsRef.current - 1);
            }
        };
        authQueueRef.current = authQueueRef.current.then(runLogin, runLogin);
        await authQueueRef.current;
    }, [commitAuthenticatedUser]);


    const logout = useCallback(async () => {
        mutationRevisionRef.current += 1;
        readRevisionRef.current += 1;
        pendingMutationsRef.current += 1;
        const mutationRevision = mutationRevisionRef.current;
        setError(null);
        const runLogout = async () => {
            try {
                if (mutationRevisionRef.current !== mutationRevision) return;
                let response: Response;
                try {
                    response = await fetch(`${getApiBase()}/auth/logout`, {
                        method: 'POST',
                        credentials: 'include',
                    });
                } catch {
                    if (mutationRevisionRef.current !== mutationRevision) return;
                    setError('Connection failed');
                    setIsLoading(false);
                    return;
                }
                if (mutationRevisionRef.current !== mutationRevision) return;
                if (!response.ok) {
                    setError('Connection failed');
                    setIsLoading(false);
                    return;
                }
                setUser(null);
                setTenants([]);
                setError(null);
                setIsLoading(false);
            } finally {
                pendingMutationsRef.current = Math.max(0, pendingMutationsRef.current - 1);
            }
        };
        authQueueRef.current = authQueueRef.current.then(runLogout, runLogout);
        await authQueueRef.current;
    }, []);


    useEffect(() => {
        if (initialized.current) return;
        initialized.current = true;
        void Promise.resolve().then(refreshUser);
    }, [refreshUser]);

    const value = useMemo<AuthContextValue>(() => ({
        user,
        tenants,
        isLoading,
        error,
        login,
        logout,
        refreshUser,
    }), [user, tenants, isLoading, error, login, logout, refreshUser]);

    return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
