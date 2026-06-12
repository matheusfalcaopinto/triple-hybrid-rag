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

    const refreshUser = useCallback(async () => {
        setIsLoading(true);
        setError(null);
        try {
            const response = await fetch(`${getApiBase()}/auth/me`, {
                credentials: 'include',
            });
            if (!response.ok) {
                if (response.status === 401) {
                    setUser(null);
                    setTenants([]);
                    return;
                }
                throw new Error('Connection failed');
            }
            const data: UserWithTenants = await response.json();
            setUser({
                id: data.id,
                email: data.email,
                display_name: data.display_name,
                is_admin: data.is_admin,
                created_at: data.created_at,
            });
            setTenants(data.tenants);
        } catch (err) {
            console.error('AuthContext refreshUser failed:', err);
            setUser(null);
            setTenants([]);
        } finally {
            setIsLoading(false);
        }
    }, []);

    const login = useCallback(async (email: string, password: string) => {
        setError(null);
        const response = await fetch(`${getApiBase()}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'include',
            body: JSON.stringify({ email, password }),
        });

        if (!response.ok) {
            if (response.status === 401) {
                const body = await response.json().catch(() => ({}));
                const detail: string | undefined = (body as Record<string, unknown>).detail as string | undefined;
                const message = detail || 'Invalid email or password';
                setError(message);
                throw new Error(message);
            }
            setError('Connection failed');
            throw new Error('Connection failed');
        }

        const data: LoginResponse = await response.json();
        setUser(data.user);
        setTenants(data.tenants);
    }, []);

    const logout = useCallback(async () => {
        try {
            await fetch(`${getApiBase()}/auth/logout`, {
                method: 'POST',
                credentials: 'include',
            });
        } finally {
            setUser(null);
            setTenants([]);
            setError(null);
        }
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
