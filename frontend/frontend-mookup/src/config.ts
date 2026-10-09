/**
 * Application configuration
 */

const mockDataRequested = import.meta.env.VITE_ENABLE_MOCK_DATA === 'true';
const mockDataAllowed = import.meta.env.DEV && mockDataRequested;
const mockDataIgnoredReason =
  mockDataRequested && !import.meta.env.DEV
    ? 'VITE_ENABLE_MOCK_DATA is ignored outside local development'
    : null;

if (mockDataIgnoredReason) {
  console.warn(mockDataIgnoredReason);
}

export const config = {
  // API Configuration
  apiBaseUrl:
    import.meta.env.VITE_API_BASE_URL ||
    (import.meta.env.PROD ? window.location.origin : 'http://localhost:8000'),
  apiVersion: 'v1',
  
  // Auth Configuration
  accessTokenKey: 'access_token',
  tokenType: 'Bearer',
  
  // SSE Configuration
  sseReconnectDelay: 3000, // ms
  sseHeartbeatTimeout: 45000, // ms
  
  // Feature flags
  enableMockData: mockDataAllowed,
  mockDataIgnoredReason,
  enableDevTools: import.meta.env.DEV,
} as const;

// Computed API URL with version
export const API_URL = `${config.apiBaseUrl}/api/${config.apiVersion}`;

// Environment checks
export const isDevelopment = import.meta.env.DEV;
export const isProduction = import.meta.env.PROD;
