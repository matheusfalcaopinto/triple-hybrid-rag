import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import type { ConfigItem, MemoryApiResponse, MemoryRecord } from '../hooks/useApi';
import { MemoryPage } from './MemoryPage';

type Deferred<T> = {
    promise: Promise<T>;
    resolve: (value: T) => void;
    reject: (reason?: unknown) => void;
};

type TenantState = { tenantId: string; subjectId: string };

type CapturedRequest = {
    key: string;
    method: string;
    path: string;
    tenantId: string | null;
    body: string | null;
    response: Deferred<Response>;
};

const tenantState = vi.hoisted((): TenantState => ({
    tenantId: 'tenant-a',
    subjectId: 'subject-a',
}));

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(() => ({
        tenantId: tenantState.tenantId,
        subjectId: tenantState.subjectId,
        session: null,
        loading: false,
        isReady: true,
        error: null,
        persistenceDegraded: false,
        persistenceMessage: null,
        setTenantId: vi.fn(),
        refreshSession: vi.fn(),
    })),
}));

function deferred<T>(): Deferred<T> {
    let resolve!: (value: T) => void;
    let reject!: (reason?: unknown) => void;
    const promise = new Promise<T>((innerResolve, innerReject) => {
        resolve = innerResolve;
        reject = innerReject;
    });
    return { promise, resolve, reject };
}

function setScope(tenantId: string, subjectId: string): void {
    tenantState.tenantId = tenantId;
    tenantState.subjectId = subjectId;
}

function requestPath(input: RequestInfo | URL): string {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    const parsed = new URL(raw, 'http://localhost');
    return `${parsed.pathname}${parsed.search}`;
}

function requestTenant(options?: RequestInit): string | null {
    return new Headers(options?.headers).get('X-Tenant-ID');
}

function requestBody(options?: RequestInit): string | null {
    return typeof options?.body === 'string' ? options.body : null;
}

function keyFor(method: string, path: string, tenantId: string | null): string {
    return `${method}:${path}:${tenantId ?? ''}`;
}

function jsonResponse(payload: unknown, status = 200): Response {
    return new Response(JSON.stringify(payload), {
        status,
        headers: { 'Content-Type': 'application/json' },
    });
}

function installFetch() {
    const requests: CapturedRequest[] = [];
    const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation((input, options) => {
        const method = options?.method ?? 'GET';
        const path = requestPath(input);
        const tenantId = requestTenant(options);
        const response = deferred<Response>();
        requests.push({
            key: keyFor(method, path, tenantId),
            method,
            path,
            tenantId,
            body: requestBody(options),
            response,
        });
        return response.promise.then((value) => value.clone());
    });

    function matching(method: string, path: string, tenantId: string | null): CapturedRequest[] {
        const key = keyFor(method, path, tenantId);
        return requests.filter((request) => request.key === key);
    }

    function resolve(
        method: string,
        path: string,
        tenantId: string | null,
        payload: unknown,
        options: { status?: number; index?: number } = {},
    ): void {
        const request = matching(method, path, tenantId)[options.index ?? 0];
        if (!request) throw new Error(`No pending request for ${keyFor(method, path, tenantId)} at index ${options.index ?? 0}`);
        request.response.resolve(jsonResponse(payload, options.status ?? 200));
    }

    return { fetch, requests, matching, resolve };
}

function memory(state: TenantState, memoryId: string, text: string): MemoryRecord {
    return {
        memory_id: memoryId,
        tenant_id: state.tenantId,
        subject_id: state.subjectId,
        text,
        evidence_links: [],
        metadata: {},
        scope: 'user',
        status: 'active',
        confidence: 1,
        created_at: '2026-09-15T00:00:00Z',
        updated_at: '2026-09-15T00:00:00Z',
        compression: {},
        contradiction: {},
        retention: {},
    };
}

function memoryResponse(state: TenantState, memories: MemoryRecord[]): MemoryApiResponse {
    return {
        provider: `provider-${state.tenantId}`,
        tenant_id: state.tenantId,
        subject_id: state.subjectId,
        compression_enabled: false,
        memories,
    };
}

function configResponse(): { config: Record<string, ConfigItem>; categories: string[] } {
    return {
        categories: ['memory'],
        config: {
            rag_memory_store_provider: {
                value: 'local',
                category: 'memory',
                type: 'string',
                description: 'Memory provider',
            },
            rag_memory_compression_enabled: {
                value: false,
                category: 'memory',
                type: 'boolean',
                description: 'Memory compression',
            },
        },
    };
}

async function flush(): Promise<void> {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
    });
}

async function resolveInitial(
    api: ReturnType<typeof installFetch>,
    state: TenantState,
    memories: MemoryRecord[],
    options: { index?: number } = {},
): Promise<void> {
    await flush();
    await act(async () => {
        api.resolve('GET', '/api/config', state.tenantId, configResponse(), { index: options.index });
        api.resolve('GET', '/v1/memory/export?include_deleted=false', state.tenantId, memoryResponse(state, memories), { index: options.index });
    });
    await flush();
}

beforeEach(() => {
    setScope('tenant-a', 'subject-a');
    vi.mocked(useTenant).mockClear();
});

afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
});

describe('MemoryPage tenant and subject scope isolation', () => {
    it('ignores delayed previous-tenant export results after tenant switch', async () => {
        const api = installFetch();
        const tenantA = { tenantId: 'tenant-a', subjectId: 'subject-a' };
        const tenantB = { tenantId: 'tenant-b', subjectId: 'subject-b' };
        const { rerender } = render(<MemoryPage />);
        await flush();
        expect(api.matching('GET', '/v1/memory/export?include_deleted=false', 'tenant-a')).toHaveLength(1);

        setScope('tenant-b', 'subject-b');
        rerender(<MemoryPage />);
        await resolveInitial(api, tenantB, [memory(tenantB, 'memory-b', 'tenant B authorized memory')]);
        expect(await screen.findByText('tenant B authorized memory')).toBeTruthy();

        await act(async () => {
            api.resolve('GET', '/api/config', tenantA.tenantId, configResponse());
            api.resolve(
                'GET',
                '/v1/memory/export?include_deleted=false',
                tenantA.tenantId,
                memoryResponse(tenantA, [memory(tenantA, 'memory-a', 'tenant A late memory')]),
            );
        });
        await flush();

        expect(screen.queryByText('tenant A late memory')).toBeNull();
        expect(screen.getByText('tenant B authorized memory')).toBeTruthy();
        expect(screen.getByLabelText('Memory tenant subject').textContent).toBe('tenant-b / subject-b');
    });

    it('reloads same-tenant memory and clears transient form state when only the subject changes', async () => {
        const api = installFetch();
        const subjectA = { tenantId: 'tenant-a', subjectId: 'subject-a' };
        const subjectB = { tenantId: 'tenant-a', subjectId: 'subject-b' };
        const { rerender } = render(<MemoryPage />);
        await resolveInitial(api, subjectA, [memory(subjectA, 'memory-a1', 'same tenant memory before subject switch')]);
        expect(await screen.findByText('same tenant memory before subject switch')).toBeTruthy();

        fireEvent.change(screen.getByLabelText('Search memory'), { target: { value: 'draft search query' } });
        fireEvent.click(screen.getByRole('button', { name: 'Store Memory' }));
        expect(screen.getByText('Memory text is required')).toBeTruthy();
        fireEvent.change(screen.getByLabelText('Memory Text'), { target: { value: 'draft local memory text' } });

        setScope('tenant-a', 'subject-b');
        rerender(<MemoryPage />);
        await flush();
        expect(api.matching('GET', '/v1/memory/export?include_deleted=false', 'tenant-a')).toHaveLength(2);
        await resolveInitial(api, subjectB, [memory(subjectB, 'memory-a2', 'same tenant memory after subject switch')], { index: 1 });

        expect(screen.queryByText('Memory text is required')).toBeNull();
        expect((screen.getByLabelText('Search memory') as HTMLInputElement).value).toBe('');
        expect((screen.getByLabelText('Memory Text') as HTMLTextAreaElement).value).toBe('');
        expect(screen.queryByText('same tenant memory before subject switch')).toBeNull();
        expect(screen.getByText('same tenant memory after subject switch')).toBeTruthy();
        expect(screen.getByLabelText('Memory tenant subject').textContent).toBe('tenant-a / subject-b');
    });

    it('preserves an already-submitted create request but does not show its late success after tenant switch', async () => {
        const api = installFetch();
        const tenantA = { tenantId: 'tenant-a', subjectId: 'subject-a' };
        const tenantB = { tenantId: 'tenant-b', subjectId: 'subject-b' };
        const { rerender } = render(<MemoryPage />);
        await resolveInitial(api, tenantA, []);

        fireEvent.change(screen.getByLabelText('Memory Text'), { target: { value: 'tenant A submitted memory' } });
        fireEvent.click(screen.getByRole('button', { name: 'Store Memory' }));
        await flush();
        const createRequests = api.matching('POST', '/v1/memory', 'tenant-a');
        expect(createRequests).toHaveLength(1);
        expect(createRequests[0].body).toContain('tenant A submitted memory');

        setScope('tenant-b', 'subject-b');
        rerender(<MemoryPage />);
        await resolveInitial(api, tenantB, [memory(tenantB, 'memory-b', 'tenant B memory after switch')]);
        expect(await screen.findByText('tenant B memory after switch')).toBeTruthy();

        await act(async () => {
            api.resolve(
                'POST',
                '/v1/memory',
                tenantA.tenantId,
                { ...memoryResponse(tenantA, []), memory: memory(tenantA, 'created-a', 'tenant A late create success') },
            );
        });
        await flush();

        expect(screen.queryByText('tenant A late create success')).toBeNull();
        expect(screen.queryByText('Stored memory created-a')).toBeNull();
        expect(screen.getByText('tenant B memory after switch')).toBeTruthy();
        expect(api.matching('POST', '/v1/memory', 'tenant-b')).toHaveLength(0);
    });

    it('does not leak a delayed previous-tenant create error into the new tenant view', async () => {
        const api = installFetch();
        const tenantA = { tenantId: 'tenant-a', subjectId: 'subject-a' };
        const tenantB = { tenantId: 'tenant-b', subjectId: 'subject-b' };
        const { rerender } = render(<MemoryPage />);
        await resolveInitial(api, tenantA, []);

        fireEvent.change(screen.getByLabelText('Memory Text'), { target: { value: 'tenant A erroring memory' } });
        fireEvent.click(screen.getByRole('button', { name: 'Store Memory' }));
        await flush();
        expect(api.matching('POST', '/v1/memory', 'tenant-a')).toHaveLength(1);

        setScope('tenant-b', 'subject-b');
        rerender(<MemoryPage />);
        await resolveInitial(api, tenantB, [memory(tenantB, 'memory-b', 'tenant B visible memory')]);

        await act(async () => {
            api.resolve('POST', '/v1/memory', tenantA.tenantId, { detail: 'tenant A create failed' }, { status: 500 });
        });
        await flush();

        expect(screen.queryByText('tenant A create failed')).toBeNull();
        expect(screen.getByText('tenant B visible memory')).toBeTruthy();
    });
});
