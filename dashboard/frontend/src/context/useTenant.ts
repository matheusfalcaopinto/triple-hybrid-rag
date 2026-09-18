import { useContext, createContext } from 'react';
import type { DashboardSession } from './tenantHelpers';

export type { DashboardSession } from './tenantHelpers';

export interface TenantContextValue {
    tenantId: string;
    subjectId: string;
    session: DashboardSession | null;
    loading: boolean;
    isReady: boolean;
    error: string | null;
    persistenceDegraded: boolean;
    persistenceMessage: string | null;
    setTenantId: (tenantId: string) => Promise<void>;
    refreshSession: () => Promise<void>;
}

export const TenantContext = createContext<TenantContextValue | null>(null);

export function useTenant(): TenantContextValue {
    const value = useContext(TenantContext);
    if (value === null) {
        throw new Error('useTenant must be used within TenantProvider');
    }
    return value;
}
