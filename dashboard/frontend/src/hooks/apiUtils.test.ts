/**
 * Unit tests for the shared API helper functions in `src/hooks/apiUtils.ts`.
 *
 * These tests lock the contract for URL construction across dev / production
 * modes and the 204 / empty-body fetch behaviour. They are run by Vitest via
 * `npm run test` and do NOT require a running backend.
 */

import { describe, it, expect } from 'vitest';

import { getApiBase, getV1Base, resolveApiUrl, readJsonResponse } from './apiUtils';

describe('getApiBase', () => {
    it('returns the Vite dev proxy path in dev mode', () => {
        expect(getApiBase(true, 'myhost.example')).toBe('/api');
    });

    it('builds an https://<host>:8009/api URL in production mode', () => {
        expect(getApiBase(false, 'dashboard.example.com')).toBe(
            'https://dashboard.example.com:8009/api',
        );
    });

    it('falls back to "localhost" when no hostname is supplied in production', () => {
        expect(getApiBase(false)).toBe('https://localhost:8009/api');
    });
});

describe('getV1Base', () => {
    it('returns the Vite dev proxy path in dev mode', () => {
        expect(getV1Base(true, 'myhost.example')).toBe('/v1');
    });

    it('builds an https://<host>:8009/v1 URL in production mode', () => {
        expect(getV1Base(false, 'dashboard.example.com')).toBe(
            'https://dashboard.example.com:8009/v1',
        );
    });
});

describe('resolveApiUrl', () => {
    const apiBase = 'https://dashboard.example.com:8009/api';
    const v1Base = 'https://dashboard.example.com:8009/v1';

    describe('production mode (explicit https bases)', () => {
        it('routes /v1/* endpoints to the v1 base', () => {
            expect(resolveApiUrl('/v1/history', apiBase, v1Base)).toBe(
                'https://dashboard.example.com:8009/v1/history',
            );
        });

        it('routes /v1/* nested paths correctly (e.g. /v1/claims/abc/evidence)', () => {
            expect(
                resolveApiUrl('/v1/claims/abc-123/evidence', apiBase, v1Base),
            ).toBe('https://dashboard.example.com:8009/v1/claims/abc-123/evidence');
        });

        it('routes /api/* endpoints to the api base (passthrough)', () => {
            expect(resolveApiUrl('/api/health', apiBase, v1Base)).toBe(
                'https://dashboard.example.com:8009/api/api/health',
            );
        });

        it('routes non-prefixed endpoints to the api base', () => {
            expect(resolveApiUrl('/health', apiBase, v1Base)).toBe(
                'https://dashboard.example.com:8009/api/health',
            );
        });
    });

    describe('dev mode (Vite proxy bases)', () => {
        const devApiBase = '/api';
        const devV1Base = '/v1';

        it('routes /v1/* endpoints to the Vite /v1 proxy', () => {
            expect(resolveApiUrl('/v1/history', devApiBase, devV1Base)).toBe(
                '/v1/history',
            );
        });

        it('routes non-prefixed endpoints to the Vite /api proxy', () => {
            expect(resolveApiUrl('/health', devApiBase, devV1Base)).toBe('/api/health');
        });
    });

    describe('acceptance: dev and production both produce absolute same-shape URLs for /v1/history', () => {
        it('dev mode: resolveApiUrl("/v1/history", "/api", "/v1") === "/v1/history"', () => {
            expect(resolveApiUrl('/v1/history', '/api', '/v1')).toBe('/v1/history');
        });

        it('production mode: resolveApiUrl("/v1/history", "https://<host>:8009/api", "https://<host>:8009/v1") === "https://<host>:8009/v1/history"', () => {
            const host = 'dashboard.example.com';
            const apiBase = `https://${host}:8009/api`;
            const v1Base = `https://${host}:8009/v1`;
            expect(resolveApiUrl('/v1/history', apiBase, v1Base)).toBe(
                `https://${host}:8009/v1/history`,
            );
        });
    });
});

describe('readJsonResponse — 204 and empty-body handling', () => {
    // Minimal Response-shaped mock. We don't use the global `Response` constructor
    // because jsdom (and the spec) reject 204/205 with a non-null body — but
    // our function only reads `.status`, `.headers.get('content-length')`, and
    // `.text()`, so a hand-rolled object is sufficient and lets us exercise
    // every code path including 204/205.
    function makeResponse(status: number, body: string, contentLength?: string): {
        status: number;
        headers: { get(name: string): string | null };
        text(): Promise<string>;
    } {
        const headers = new Map<string, string>();
        if (contentLength !== undefined) {
            headers.set('content-length', contentLength);
        }
        return {
            status,
            headers: {
                get(name: string): string | null {
                    return headers.has(name) ? (headers.get(name) as string) : null;
                },
            },
            text(): Promise<string> {
                return Promise.resolve(body);
            },
        };
    }

    it('resolves to undefined for a 204 No Content response without throwing', async () => {
        const response = makeResponse(204, '');
        await expect(readJsonResponse(response as unknown as Response)).resolves.toBeUndefined();
    });

    it('resolves to undefined for a 205 Reset Content response without throwing', async () => {
        const response = makeResponse(205, '');
        await expect(readJsonResponse(response as unknown as Response)).resolves.toBeUndefined();
    });

    it('resolves to undefined for a 200 response with content-length: 0 (no body)', async () => {
        const response = makeResponse(200, '', '0');
        await expect(readJsonResponse(response as unknown as Response)).resolves.toBeUndefined();
    });

    it('resolves to undefined for a 200 response with a whitespace-only body', async () => {
        const response = makeResponse(200, '   \n\t  ');
        await expect(readJsonResponse(response as unknown as Response)).resolves.toBeUndefined();
    });

    it('resolves to undefined for a 200 response with an empty body string', async () => {
        const response = makeResponse(200, '');
        await expect(readJsonResponse(response as unknown as Response)).resolves.toBeUndefined();
    });

    it('parses a non-empty JSON body into the expected type', async () => {
        const response = makeResponse(
            200,
            JSON.stringify({ status: 'ok', count: 3 }),
        );
        const result = await readJsonResponse<{ status: string; count: number }>(response as unknown as Response);
        expect(result).toEqual({ status: 'ok', count: 3 });
    });
});
