import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import type { LlmProfileListResponse, LlmProfileReadinessResponse, LlmProviderProfile, ProviderKind } from '../types';
import { ProvidersPage } from './ProvidersPage';

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(),
}));

const mockUseTenant = vi.mocked(useTenant);

type Deferred<T> = {
    promise: Promise<T>;
    resolve: (value: T) => void;
};

function deferred<T>(): Deferred<T> {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>(fulfill => { resolve = fulfill; });
    return { promise, resolve };
}

function selectTenant(tenantId: string, subjectId = 'subject-1') {
    mockUseTenant.mockReturnValue({ tenantId, subjectId } as ReturnType<typeof useTenant>);
}

function jsonResponse(payload: unknown): Response {
    return new Response(JSON.stringify(payload), {
        headers: { 'Content-Type': 'application/json' },
    });
}

function requestTenant(options?: RequestInit): string | null {
    return new Headers(options?.headers).get('X-Tenant-ID');
}

function requestPath(input: RequestInfo | URL): string {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    return new URL(raw, 'http://localhost').pathname;
}

function requestKind(input: RequestInfo | URL): string | null {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    return new URL(raw, 'http://localhost').searchParams.get('kind');
}

function profile(overrides: Partial<LlmProviderProfile> = {}): LlmProviderProfile {
    const kind = overrides.provider_kind ?? 'llm';
    return {
        id: overrides.id ?? `${overrides.tenant_id ?? 'tenant-a'}-${kind}-profile`,
        tenant_id: overrides.tenant_id ?? 'tenant-a',
        provider_type: overrides.provider_type ?? 'local_vrag',
        provider_kind: kind,
        display_name: overrides.display_name ?? `${overrides.tenant_id ?? 'tenant-a'} ${kind}`,
        base_url: overrides.base_url ?? 'http://127.0.0.1:8000/v1',
        model: overrides.model ?? `${kind}-model`,
        config: overrides.config ?? {},
        has_api_key: overrides.has_api_key ?? false,
        secret_updated_at: overrides.secret_updated_at ?? null,
        is_active: overrides.is_active ?? false,
        readiness_status: overrides.readiness_status ?? 'ready',
        readiness_checked_at: overrides.readiness_checked_at ?? '2026-09-15T00:00:00Z',
        dimensions: overrides.dimensions,
        task_query: overrides.task_query,
        task_passage: overrides.task_passage,
        top_n: overrides.top_n,
        created_at: overrides.created_at ?? '2026-09-15T00:00:00Z',
        updated_at: overrides.updated_at ?? '2026-09-15T00:00:00Z',
    };
}

function profileList(
    tenantId: string,
    profiles: LlmProviderProfile[],
    activeProfileId: string | null = profiles.find(p => p.is_active)?.id ?? null,
): LlmProfileListResponse {
    return {
        api_version: 'v1',
        tenant_id: tenantId,
        active_profile_id: activeProfileId,
        profiles,
        catalog: {
            openai_compatible: {
                provider_type: 'openai_compatible',
                display_name: 'OpenAI Compatible',
                description: '',
                requires_api_key: false,
                default_base_url: 'http://127.0.0.1:8000/v1',
                default_model: 'model',
                fields: [],
            },
            local_vrag: {
                provider_type: 'local_vrag',
                display_name: 'Local VRAG',
                description: '',
                requires_api_key: false,
                default_base_url: 'http://127.0.0.1:8000/v1',
                default_model: 'model',
                fields: [],
            },
            ollama: {
                provider_type: 'ollama',
                display_name: 'Ollama',
                description: '',
                requires_api_key: false,
                default_base_url: 'http://127.0.0.1:11434',
                default_model: 'llama3',
                fields: [],
            },
            anthropic: {
                provider_type: 'anthropic',
                display_name: 'Anthropic',
                description: '',
                requires_api_key: true,
                default_base_url: 'https://api.anthropic.com',
                default_model: 'claude',
                fields: [],
            },
        },
        warnings: [],
    };
}

function readinessPayload(profileId: string): LlmProfileReadinessResponse {
    return {
        profile_id: profileId,
        readiness_status: 'ready',
        readiness_checked_at: '2026-09-15T00:00:00Z',
        readiness: {
            ready: true,
            connection_attempted: true,
            condition_status: {
                Configured: true,
                PolicyAllowed: true,
                EndpointSafe: true,
                Reachable: true,
                Authenticated: true,
                ModelCompatible: true,
                Ready: true,
            },
            conditions: [
                { condition: 'Configured', status: true, detail: 'ready' },
            ],
            warnings: [],
        },
    };
}

function pendingFetch() {
    const responses = new Map<string, Deferred<Response>>();
    const keyFor = (tenant: string | null, kind: string | null, path: string, method: string) => (
        `${method}:${path}:${tenant ?? ''}:${kind ?? 'all'}`
    );
    const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation((input, options) => {
        const method = options?.method ?? 'GET';
        const path = requestPath(input);
        const key = keyFor(requestTenant(options), requestKind(input), path, method);
        let entry = responses.get(key);
        if (!entry) {
            entry = deferred<Response>();
            responses.set(key, entry);
        }
        return entry.promise.then(response => response.clone());
    });
    return {
        fetch,
        resolveList(tenantId: string, kind: ProviderKind | null, profiles: LlmProviderProfile[]) {
            const key = keyFor(tenantId, kind, '/v1/llm-profiles', 'GET');
            const entry = responses.get(key);
            if (!entry) throw new Error(`No pending list request for ${key}`);
            entry.resolve(jsonResponse(profileList(tenantId, profiles)));
        },
        resolveReadiness(profileId: string) {
            const key = `POST:/v1/llm-profiles/${profileId}/readiness:tenant-a:all`;
            const entry = responses.get(key);
            if (!entry) throw new Error(`No pending readiness request for ${key}`);
            entry.resolve(jsonResponse(readinessPayload(profileId)));
        },
    };
}

beforeEach(() => {
    selectTenant('tenant-a');
});

afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
});

describe('ProvidersPage scope isolation', () => {
    it.each(['tenant', 'subject', 'kind', 'unmount'] as const)(
        'aborts structured output when the %s scope ends', async (scope) => {
            const api = pendingFetch();
            const { rerender, unmount } = render(<ProvidersPage />);
            await waitFor(() => expect(api.fetch).toHaveBeenCalled());
            await act(async () => {
                api.resolveList('tenant-a', 'llm', [profile()]);
                api.resolveList('tenant-a', null, [profile()]);
            });
            fireEvent.click(await screen.findByRole('button', { name: 'Generate structured output' }));
            await waitFor(() => expect(api.fetch.mock.calls.some(([input]) => (
                requestPath(input) === '/v1/providers/structured-output'
            ))).toBe(true));
            const signal = api.fetch.mock.calls.find(([input]) => (
                requestPath(input) === '/v1/providers/structured-output'
            ))?.[1]?.signal;
            expect(signal?.aborted).toBe(false);

            if (scope === 'unmount') {
                unmount();
            } else if (scope === 'kind') {
                fireEvent.click(screen.getByTestId('kind-tab-embedding'));
            } else {
                selectTenant(scope === 'tenant' ? 'tenant-b' : 'tenant-a', scope === 'subject' ? 'subject-2' : 'subject-1');
                rerender(<ProvidersPage />);
            }

            expect(signal?.aborted).toBe(true);
        },
    );

    it('clears tenant profiles, active badge, and modal fields immediately when the tenant changes', async () => {
        const api = pendingFetch();
        const { rerender } = render(<ProvidersPage />);
        await waitFor(() => expect(api.fetch).toHaveBeenCalled());

        const tenantAProfile = profile({
            id: 'tenant-a-llm-profile',
            tenant_id: 'tenant-a',
            provider_kind: 'llm',
            display_name: 'Tenant A LLM',
            is_active: true,
        });
        await act(async () => {
            api.resolveList('tenant-a', 'llm', [tenantAProfile]);
            api.resolveList('tenant-a', null, [tenantAProfile]);
        });
        expect(await screen.findByText('Tenant A LLM')).toBeTruthy();
        expect(screen.getByText('Active')).toBeTruthy();

        fireEvent.click(screen.getByText('Local VRAG'));
        fireEvent.change(screen.getByPlaceholderText('e.g. Production OpenAI'), {
            target: { value: 'Tenant A private profile name' },
        });
        expect(screen.getByDisplayValue('Tenant A private profile name')).toBeTruthy();

        selectTenant('tenant-b');
        rerender(<ProvidersPage />);

        expect(screen.queryByText('Tenant A LLM')).toBeNull();
        expect(screen.queryByText('Active')).toBeNull();
        expect(screen.queryByText('Add Provider Profile')).toBeNull();
        expect(screen.queryByDisplayValue('Tenant A private profile name')).toBeNull();

        await act(async () => {
            api.resolveList('tenant-b', 'llm', [profile({ tenant_id: 'tenant-b', display_name: 'Tenant B LLM' })]);
        });
        expect(await screen.findByText('Tenant B LLM')).toBeTruthy();
    });

    it('ignores a late tenant A list response after tenant B has loaded', async () => {
        const api = pendingFetch();
        const { rerender } = render(<ProvidersPage />);
        await waitFor(() => expect(api.fetch).toHaveBeenCalled());

        selectTenant('tenant-b');
        rerender(<ProvidersPage />);
        await waitFor(() => expect(api.fetch.mock.calls.some(([input, options]) => (
            requestTenant(options) === 'tenant-b' && requestKind(input) === 'llm'
        ))).toBe(true));

        await act(async () => {
            api.resolveList('tenant-b', 'llm', [profile({ tenant_id: 'tenant-b', display_name: 'Tenant B LLM' })]);
        });
        expect(await screen.findByText('Tenant B LLM')).toBeTruthy();

        await act(async () => {
            api.resolveList('tenant-a', 'llm', [profile({ tenant_id: 'tenant-a', display_name: 'Late Tenant A LLM' })]);
        });
        expect(screen.queryByText('Late Tenant A LLM')).toBeNull();
        expect(screen.getByText('Tenant B LLM')).toBeTruthy();
    });

    it('clears the loaded LLM scope while the embedding tab loads', async () => {
        const api = pendingFetch();
        render(<ProvidersPage />);
        await waitFor(() => expect(api.fetch).toHaveBeenCalled());
        await act(async () => {
            const llm = profile({ display_name: 'Tenant A LLM', is_active: true });
            api.resolveList('tenant-a', 'llm', [llm]);
            api.resolveList('tenant-a', null, [llm]);
        });
        expect(await screen.findByText('Tenant A LLM')).toBeTruthy();
        fireEvent.click(screen.getByTestId('kind-tab-embedding'));
        expect(screen.queryByText('Tenant A LLM')).toBeNull();
        expect(screen.getByText('Loading provider profiles...')).toBeTruthy();
        await waitFor(() => expect(api.fetch.mock.calls.some(([input, options]) => (
            requestTenant(options) === 'tenant-a' && requestKind(input) === 'embedding'
        ))).toBe(true));

        await act(async () => {
            api.resolveList('tenant-a', 'embedding', [profile({
                tenant_id: 'tenant-a',
                provider_kind: 'embedding',
                display_name: 'Tenant A Embedding',
                dimensions: 1024,
            })]);
        });
        expect(await screen.findByText('Tenant A Embedding')).toBeTruthy();

        expect(screen.queryByText('Tenant A LLM')).toBeNull();
        expect(screen.getByText('Tenant A Embedding')).toBeTruthy();
    });

    it('does not render a pending readiness result after the profile scope changes', async () => {
        const api = pendingFetch();
        const { rerender } = render(<ProvidersPage />);
        await waitFor(() => expect(api.fetch).toHaveBeenCalled());
        const tenantAProfile = profile({ id: 'tenant-a-llm-profile', display_name: 'Tenant A LLM' });
        await act(async () => {
            api.resolveList('tenant-a', 'llm', [tenantAProfile]);
            api.resolveList('tenant-a', null, [tenantAProfile]);
        });
        expect(await screen.findByText('Tenant A LLM')).toBeTruthy();

        fireEvent.click(screen.getByRole('button', { name: 'Check Readiness' }));
        await waitFor(() => expect(api.fetch.mock.calls.some(([input, options]) => (
            requestPath(input) === '/v1/llm-profiles/tenant-a-llm-profile/readiness' && options?.method === 'POST'
        ))).toBe(true));

        selectTenant('tenant-b');
        rerender(<ProvidersPage />);
        expect(screen.queryByText('Tenant A LLM')).toBeNull();
        await act(async () => {
            api.resolveList('tenant-b', 'llm', [profile({ tenant_id: 'tenant-b', display_name: 'Tenant B LLM' })]);
        });
        expect(await screen.findByText('Tenant B LLM')).toBeTruthy();

        await act(async () => {
            api.resolveReadiness('tenant-a-llm-profile');
        });
        expect(screen.queryByText('Configured')).toBeNull();
        expect(screen.queryByText('Tenant A LLM')).toBeNull();
    });
});
