/**
 * Authentication API service
 */

import { apiClient, tokenStorage } from '../client';
import type {
  UserLogin,
  TokenResponse,
  UserWithEstablishments,
  MeResponse,
} from '../types';

export const authApi = {
  /**
   * Login with email and password
   */
  login: async (credentials: UserLogin): Promise<TokenResponse> => {
    const response = await apiClient.post<TokenResponse>(
      '/auth/login',
      credentials,
      { skipAuth: true }
    );
    
    // Store tokens
    tokenStorage.setTokens(response.access_token);
    
    return response;
  },

  /**
   * Logout (clear tokens)
   */
  logout: (): void => {
    tokenStorage.clearTokens();
    window.dispatchEvent(new CustomEvent('auth:logout'));
  },

  /**
   * Get current user profile
   */
  getMe: async (): Promise<UserWithEstablishments> => {
    const response = await apiClient.get<MeResponse>('/auth/me');
    return {
      ...response.user,
      establishments: response.memberships,
    };
  },

  /**
   * Check if user is authenticated (has valid token)
   */
  isAuthenticated: (): boolean => {
    return !!tokenStorage.getAccessToken();
  },
};
