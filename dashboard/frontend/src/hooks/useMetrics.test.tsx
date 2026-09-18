import { act, cleanup, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { MetricsResponse } from './useApi';
import { useMetrics } from './useApi';


function headerValue(headers: HeadersInit | undefined, name: string): string | null {
    if (!headers) return null;
    return new Headers(headers).get(name);
}

function deferred<T>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((innerResolve) => {
        resolve = innerResolve;
    });
    return { promise, resolve };
}

function metricsResponse(documents: number): MetricsResponse {
    return {
        database: {
            documents,
            parent_chunks: 0,
            child_chunks: 0,
            entities: 0,
            relations: 0,
            candidate_facts: 0,
        },
        config: {
            rag_enabled: true,
            lexical_enabled: true,
            semantic_enabled: true,
            graph_enabled: true,
            rerank_enabled: false,
            hyde_enabled: false,
            query_expansion_enabled: false,
            diversity_enabled: false,
            ocr_enabled: false,
            ocr_mode: 'off',
            obsidian_ingestion_enabled: false,
        },
        ingestion_jobs: {
            total: 0,
            pending: 0,
            processing: 0,
            completed: 0,
            failed: 0,
        },
    };
}

afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
});

describe('useMetrics tenant races', () => {
    it('keeps tenant B metrics when an older tenant A request resolves last', async () => {
        const tenantA = deferred<Response>();
        const tenantB = deferred<Response>();
        const fetchMock = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
            const tenant = headerValue(init?.headers, 'X-Tenant-ID');
            return tenant === 'tenant-b' ? tenantB.promise : tenantA.promise;
        });
        vi.stubGlobal('fetch', fetchMock);

        const { result, rerender } = renderHook(({ tenantId }) => useMetrics(tenantId), {
            initialProps: { tenantId: 'tenant-a' },
        });

        let tenantAFetch: Promise<MetricsResponse | null>;
        await act(async () => {
            tenantAFetch = result.current.fetchMetrics();
        });
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

        rerender({ tenantId: 'tenant-b' });
        expect(result.current.data).toBeNull();

        let tenantBFetch: Promise<MetricsResponse | null>;
        await act(async () => {
            tenantBFetch = result.current.fetchMetrics();
        });
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));

        await act(async () => {
            tenantB.resolve(new Response(JSON.stringify(metricsResponse(22)), { status: 200 }));
            await tenantBFetch;
        });
        expect(result.current.data?.database.documents).toBe(22);

        await act(async () => {
            tenantA.resolve(new Response(JSON.stringify(metricsResponse(11)), { status: 200 }));
            await tenantAFetch;
        });

        expect(result.current.data?.database.documents).toBe(22);
    });

    it('clears metrics data when the active tenant becomes unavailable', async () => {
        const tenantA = deferred<Response>();
        const fetchMock = vi.fn(() => tenantA.promise);
        vi.stubGlobal('fetch', fetchMock);

        const { result, rerender } = renderHook(({ tenantId }) => useMetrics(tenantId), {
            initialProps: { tenantId: 'tenant-a' as string | null },
        });

        let tenantAFetch: Promise<MetricsResponse | null>;
        await act(async () => {
            tenantAFetch = result.current.fetchMetrics();
        });
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
        await act(async () => {
            tenantA.resolve(new Response(JSON.stringify(metricsResponse(7)), { status: 200 }));
            await tenantAFetch;
        });
        expect(result.current.data?.database.documents).toBe(7);

        rerender({ tenantId: null });

        expect(result.current.data).toBeNull();
        expect(result.current.loading).toBe(false);
        expect(result.current.error).toBeNull();
    });
});
