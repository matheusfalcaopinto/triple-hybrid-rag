/**
 * Unit tests for the shared API helper functions in `src/hooks/apiUtils.ts`.
 *
 * These tests lock the contract for URL construction across dev / production
 * modes and the 204 / empty-body fetch behaviour. They are run by Vitest via
 * `npm run test` and do NOT require a running backend.
 */

import { describe, it, expect } from 'vitest';

import {
    getApiBase,
    getV1Base,
    mergeHeaders,
    readJsonResponse,
    readSseMessages,
    resolveApiUrl,
    tenantRequestHeaders,
} from './apiUtils';

describe('getApiBase', () => {
    it('returns the Vite dev proxy path in dev mode', () => {
        expect(getApiBase(true, 'myhost.example')).toBe('/api');
    });

    it('returns the same-origin API path in production mode', () => {
        expect(getApiBase(false, 'dashboard.example.com')).toBe('/api');
    });

    it('preserves an explicit backend origin and appends /api', () => {
        expect(getApiBase(false, 'dashboard.example.com', 'http://127.0.0.1:8019')).toBe(
            'http://127.0.0.1:8019/api',
        );
    });

    it('preserves an explicit /api base without duplicating the path', () => {
        expect(getApiBase(false, 'dashboard.example.com', 'https://api.example.com/api/')).toBe(
            'https://api.example.com/api',
        );
    });
});

describe('getV1Base', () => {
    it('returns the Vite dev proxy path in dev mode', () => {
        expect(getV1Base(true, 'myhost.example')).toBe('/v1');
    });

    it('returns the same-origin v1 path in production mode', () => {
        expect(getV1Base(false, 'dashboard.example.com')).toBe('/v1');
    });

    it('preserves an explicit backend origin and appends /v1', () => {
        expect(getV1Base(false, 'dashboard.example.com', 'http://127.0.0.1:8019')).toBe(
            'http://127.0.0.1:8019/v1',
        );
    });

    it('derives /v1 from an explicit /api base', () => {
        expect(getV1Base(false, 'dashboard.example.com', 'https://api.example.com/api/')).toBe(
            'https://api.example.com/v1',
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

    describe('acceptance: packaged and dev deployments use same-origin routes by default', () => {
        it('dev mode: resolveApiUrl("/v1/history", "/api", "/v1") === "/v1/history"', () => {
            expect(resolveApiUrl('/v1/history', '/api', '/v1')).toBe('/v1/history');
        });

        it('production mode: resolveApiUrl("/v1/history", "/api", "/v1") === "/v1/history"', () => {
            expect(resolveApiUrl('/v1/history', getApiBase(false), getV1Base(false))).toBe(
                '/v1/history',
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

describe('request headers', () => {
    it('merges tenant and caller headers without dropping overrides', () => {
        const headers = mergeHeaders(
            { 'Content-Type': 'application/json', Accept: 'application/json' },
            tenantRequestHeaders('tenant-a', 'user-1'),
            { Accept: 'text/event-stream' },
        );

        expect(headers.get('content-type')).toBe('application/json');
        expect(headers.get('accept')).toBe('text/event-stream');
        expect(headers.get('x-tenant-id')).toBe('tenant-a');
        expect(headers.get('x-subject-id')).toBe('user-1');
    });

    it('omits blank tenant and subject headers', () => {
        const headers = tenantRequestHeaders('  ', null);

        expect(headers.has('x-tenant-id')).toBe(false);
        expect(headers.has('x-subject-id')).toBe(false);
    });
});

describe('readSseMessages', () => {
    function streamResponse(chunks: string[]): Response {
        return {
            body: new ReadableStream<Uint8Array>({
                start(controller) {
                    const encoder = new TextEncoder();
                    for (const chunk of chunks) {
                        controller.enqueue(encoder.encode(chunk));
                    }
                    controller.close();
                },
            }),
        } as Response;
    }

    it('parses named SSE events split across chunks', async () => {
        const messages: Array<{ event: string; data: string }> = [];
        await readSseMessages(
            streamResponse([
                'event: token\ndata: {"token":"hel',
                'lo"}\n\n',
                'event: complete\ndata: {"answer":"hello"}\n\n',
            ]),
            (message) => messages.push(message),
        );

        expect(messages).toEqual([
            { event: 'token', data: '{"token":"hello"}' },
            { event: 'complete', data: '{"answer":"hello"}' },
        ]);
    });
});
