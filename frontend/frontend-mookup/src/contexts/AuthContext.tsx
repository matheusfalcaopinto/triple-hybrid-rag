/**
 * Authentication Context and Provider
 */

import React, { createContext, useContext, useEffect, useState, useCallback, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import { authApi } from '../api/services/auth';
import { authKeys } from '../api/hooks/useAuth';
import { tokenStorage } from '../api/client';
import { clearAllSimulationRecovery } from '../api/simulationRecovery';
import type { UserWithEstablishments, EstablishmentMembership } from '../api/types';

interface AuthContextType {
  user: UserWithEstablishments | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  currentEstablishment: EstablishmentMembership | null;
  setCurrentEstablishment: (establishment: EstablishmentMembership) => boolean;
  workspaceRevision: number;
  isRefreshingAccess: boolean;
  login: (email: string, password: string) => Promise<void>;
  logout: () => void;
  refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

interface AuthProviderProps {
  children: React.ReactNode;
}

export function AuthProvider({ children }: AuthProviderProps) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const navigateRef = useRef(navigate);
  navigateRef.current = navigate;
  const [session, setSession] = useState<{
    user: UserWithEstablishments | null;
    establishmentId: string | null;
  }>({ user: null, establishmentId: null });
  const sessionRef = useRef(session);
  const [isLoading, setIsLoading] = useState(true);
  const [isRefreshingAccess, setIsRefreshingAccess] = useState(false);
  const [workspaceRevision, setWorkspaceRevision] = useState(0);
  const authEpoch = useRef(0);
  const refreshRequest = useRef(0);
  const mounted = useRef(false);

  // Selection stores only an ID. Names and permissions always come from /auth/me.
  const commitUser = useCallback((user: UserWithEstablishments | null, preferredId: string | null) => {
    const previous = sessionRef.current;
    if (previous.user?.id && previous.user.id !== user?.id) {
      clearAllSimulationRecovery();
    }
    const previousMembership = previous.user?.establishments.find(
      (entry) => entry.establishment_id === previous.establishmentId
    );
    const selected = user?.establishments.find((entry) => entry.establishment_id === preferredId)
      ?? user?.establishments.find((entry) => entry.establishment_id === user.default_establishment_id)
      ?? user?.establishments[0]
      ?? null;
    const next = { user, establishmentId: selected?.establishment_id ?? null };
    const workspaceChanged = previous.establishmentId !== next.establishmentId
      || previousMembership?.role !== selected?.role
      || previous.user?.id !== user?.id;
    sessionRef.current = next;
    setSession(next);
    if (next.establishmentId) {
      localStorage.setItem('current_establishment_id', next.establishmentId);
    } else {
      localStorage.removeItem('current_establishment_id');
    }
    if (workspaceChanged) {
      queryClient.clear();
      setWorkspaceRevision((revision) => revision + 1);
      if (previous.user && user) navigateRef.current('/dashboard', { replace: true });
    }
    if (user) queryClient.setQueryData(authKeys.me(), user);
  }, [queryClient]);

  const clearSession = useCallback(() => {
    authEpoch.current += 1;
    refreshRequest.current += 1;
    clearAllSimulationRecovery();
    tokenStorage.clearTokens();
    commitUser(null, null);
    queryClient.clear();
    setIsLoading(false);
    setIsRefreshingAccess(false);
  }, [commitUser, queryClient]);

  // Load user on mount
  useEffect(() => {
    mounted.current = true;
    const epoch = ++authEpoch.current;
    const loadUser = async () => {
      const token = tokenStorage.getAccessToken();
      if (!token) {
        commitUser(null, null);
        setIsLoading(false);
        return;
      }
      try {
        const userData = await authApi.getMe();
        if (mounted.current && epoch === authEpoch.current && token === tokenStorage.getAccessToken()) {
          commitUser(userData, localStorage.getItem('current_establishment_id'));
        }
      } catch (error) {
        if (mounted.current && epoch === authEpoch.current) {
          console.error('Failed to load user:', error);
          clearSession();
        }
      } finally {
        if (mounted.current && epoch === authEpoch.current) setIsLoading(false);
      }
    };
    window.addEventListener('auth:logout', clearSession);
    void loadUser();
    return () => {
      mounted.current = false;
      authEpoch.current += 1;
      window.removeEventListener('auth:logout', clearSession);
    };
  }, [clearSession, commitUser]);

  const login = useCallback(async (email: string, password: string) => {
    const epoch = ++authEpoch.current;
    const response = await authApi.login({ email, password });
    const isCurrent = () => mounted.current && epoch === authEpoch.current;
    try {
      if (!isCurrent()) throw new Error('Sign-in was cancelled.');
      const userData = await authApi.getMe();
      if (!isCurrent()) throw new Error('Sign-in was cancelled.');
      commitUser(userData, userData.default_establishment_id ?? null);
    } catch (error) {
      if (tokenStorage.getAccessToken() === response.access_token) tokenStorage.clearTokens();
      throw error;
    }
  }, [commitUser]);

  const logout = useCallback(() => {
    authApi.logout();
  }, []);

  const setCurrentEstablishment = useCallback((requested: EstablishmentMembership) => {
    if (queryClient.isMutating() > 0) return false;
    const user = sessionRef.current.user;
    if (!user?.establishments.some((entry) => entry.establishment_id === requested.establishment_id)) {
      return false;
    }
    commitUser(user, requested.establishment_id);
    return true;
  }, [commitUser, queryClient]);

  const refreshUser = useCallback(async () => {
    const token = tokenStorage.getAccessToken();
    if (!token) return;
    if (queryClient.isMutating() > 0) throw new Error('Wait for the current operation to finish.');
    const epoch = authEpoch.current;
    const requestId = ++refreshRequest.current;
    setIsRefreshingAccess(true);
    try {
      const userData = await authApi.getMe();
      if (mounted.current && epoch === authEpoch.current && requestId === refreshRequest.current
        && token === tokenStorage.getAccessToken()) {
        // A write may have started while /auth/me was in flight. Do not clear
        // its mutation ownership or reset the page until it has settled.
        if (queryClient.isMutating() > 0) throw new Error('Wait for the current operation to finish.');
        commitUser(userData, sessionRef.current.establishmentId);
      }
    } finally {
      if (mounted.current && requestId === refreshRequest.current) setIsRefreshingAccess(false);
    }
  }, [commitUser, queryClient]);

  const user = session.user;
  const currentEstablishment = user?.establishments.find(
    (entry) => entry.establishment_id === session.establishmentId
  ) ?? null;

  const value: AuthContextType = {
    user,
    isLoading,
    isAuthenticated: !!user,
    currentEstablishment,
    setCurrentEstablishment,
    workspaceRevision,
    isRefreshingAccess,
    login,
    logout,
    refreshUser,
  };

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextType {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}

/**
 * Hook to get current establishment ID for API calls
 */
export function useEstablishmentId(): string | null {
  const { currentEstablishment } = useAuth();
  return currentEstablishment?.establishment_id ?? null;
}

/**
 * Higher-order component for protected routes
 */
export function withAuth<P extends object>(
  Component: React.ComponentType<P>
): React.FC<P> {
  return function AuthenticatedComponent(props: P) {
    const { isAuthenticated, isLoading } = useAuth();

    if (isLoading) {
      return (
        <div className="flex items-center justify-center min-h-screen">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary"></div>
        </div>
      );
    }

    if (!isAuthenticated) {
      // Redirect to login
      window.location.href = '/login';
      return null;
    }

    return <Component {...props} />;
  };
}
