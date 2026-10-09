/**
 * API Client with authentication and error handling
 */

import { config, API_URL } from '../config';

// Error types
export class ApiError extends Error {
  constructor(
    public status: number,
    public statusText: string,
    public data?: unknown
  ) {
    super(`API Error: ${status} ${statusText}`);
    this.name = 'ApiError';
  }
}

export class AuthError extends ApiError {
  constructor(message: string = 'Authentication required') {
    super(401, message);
    this.name = 'AuthError';
  }
}

// Token management
const tokenStorage = {
  getAccessToken: (): string | null => {
    return localStorage.getItem(config.accessTokenKey);
  },
  
  setTokens: (accessToken: string): void => {
    localStorage.setItem(config.accessTokenKey, accessToken);
  },
  
  clearTokens: (): void => {
    localStorage.removeItem(config.accessTokenKey);
  },
};

// Request options type
interface RequestOptions extends RequestInit {
  params?: Record<string, string | number | boolean | undefined>;
  skipAuth?: boolean;
}

// Build URL with query params
function buildUrl(endpoint: string, params?: Record<string, string | number | boolean | undefined>): string {
  const url = new URL(endpoint.startsWith('http') ? endpoint : `${API_URL}${endpoint}`);
  
  if (params) {
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined) {
        url.searchParams.append(key, String(value));
      }
    });
  }
  
  return url.toString();
}

// Main fetch function
async function apiFetch<T>(
  endpoint: string,
  options: RequestOptions = {},
  responseType: 'json' | 'blob' = 'json'
): Promise<T> {
  const { params, skipAuth = false, ...fetchOptions } = options;
  
  const url = buildUrl(endpoint, params);
  
  // Setup headers
  const headers = new Headers(fetchOptions.headers);
  
  if (!headers.has('Content-Type') && fetchOptions.body && !(fetchOptions.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json');
  }
  
  let requestToken: string | null = null;

  // Add auth header if not skipped
  if (!skipAuth) {
    requestToken = tokenStorage.getAccessToken();
    if (requestToken) {
      headers.set('Authorization', `${config.tokenType} ${requestToken}`);
    }
  }
  
  // Make request
  let response = await fetch(url, {
    ...fetchOptions,
    headers,
  });
  
  // Handle 401. The control-plane currently issues access tokens only.
  if (response.status === 401 && !skipAuth) {
    if (tokenStorage.getAccessToken() === requestToken) {
      tokenStorage.clearTokens();
      window.dispatchEvent(new CustomEvent('auth:logout'));
    }
    throw new AuthError();
  }
  
  // Handle errors
  if (!response.ok) {
    let errorData: unknown;
    try {
      errorData = await response.clone().json();
    } catch {
      errorData = await response.text();
    }
    throw new ApiError(response.status, response.statusText, errorData);
  }
  
  // Handle empty responses
  if (responseType === 'blob') return response.blob() as Promise<T>;

  if (response.status === 204) {
    return undefined as T;
  }
  
  // Parse JSON
  return response.json();
}

// HTTP method helpers
export const apiClient = {
  get: <T>(endpoint: string, options?: RequestOptions) =>
    apiFetch<T>(endpoint, { ...options, method: 'GET' }),

  getBlob: (endpoint: string, options?: RequestOptions) =>
    apiFetch<Blob>(endpoint, { ...options, method: 'GET' }, 'blob'),
    
  post: <T>(endpoint: string, data?: unknown, options?: RequestOptions) =>
    apiFetch<T>(endpoint, {
      ...options,
      method: 'POST',
      body: data ? JSON.stringify(data) : undefined,
    }),
    
  put: <T>(endpoint: string, data?: unknown, options?: RequestOptions) =>
    apiFetch<T>(endpoint, {
      ...options,
      method: 'PUT',
      body: data ? JSON.stringify(data) : undefined,
    }),
    
  patch: <T>(endpoint: string, data?: unknown, options?: RequestOptions) =>
    apiFetch<T>(endpoint, {
      ...options,
      method: 'PATCH',
      body: data ? JSON.stringify(data) : undefined,
    }),
    
  delete: <T>(endpoint: string, options?: RequestOptions) =>
    apiFetch<T>(endpoint, { ...options, method: 'DELETE' }),
    
  // Upload with FormData
  upload: <T>(endpoint: string, formData: FormData, options?: RequestOptions) =>
    apiFetch<T>(endpoint, {
      ...options,
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type with boundary
    }),
};

// Export token management for auth context
export { tokenStorage };
