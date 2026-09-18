/**
 * Shared Playwright fixtures and route stubs.
 *
 * Many dashboard pages issue background fetches (e.g. /api/metrics for the
 * initial Dashboard view) on mount. If those requests go to a backend that
 * is not running, they fail with 500 and the page crashes before any of our
 * `test()` bodies can interact with it. To make every spec self-contained
 * (no live backend required), this module exports a `stubCommonRoutes`
 * helper that registers a complete set of route handlers for the endpoints
 * each page needs to mount.
 *
 * Each spec should call `await stubCommonRoutes(page)` inside its
 * `test.beforeEach` before `page.goto('/')`.
 */

import type { Page } from '@playwright/test';

interface TestUser {
    id: string;
    email: string;
    password: string;
    display_name: string;
    is_admin: boolean;
    tenants: Array<{ id: string; display_name: string; role: string }>;
}

const TEST_USERS = new Map<string, TestUser>();
let activeUserEmail: string | null = 'test@example.com';
let currentTenantId = 'default';

function defaultTenantMemberships(): TestUser['tenants'] {
    return [
        { id: 'default', display_name: 'Default Tenant', role: 'owner' },
        { id: 'tenant-a', display_name: 'Tenant A Research', role: 'member' },
    ];
}

function resetDefaultUserSession(): void {
    const user = ensureUser('test@example.com', 'test-password-123');
    user.tenants = defaultTenantMemberships();
    activeUserEmail = user.email;
    currentTenantId = 'default';
}

function ensureUser(email: string, password: string): TestUser {
    const existing = TEST_USERS.get(email);
    if (existing) return existing;
    const user: TestUser = {
        id: `user-${email.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}`,
        email,
        password,
        display_name: email.split('@')[0],
        is_admin: email.startsWith('admin') || email === 'test@example.com',
        tenants: email.startsWith('admin') ? [] : defaultTenantMemberships(),
    };
    TEST_USERS.set(email, user);
    return user;
}

ensureUser('test@example.com', 'test-password-123');
ensureUser('admin@test.local', 'test-password-123');

const METRICS_BODY = JSON.stringify({
    database: {
        documents: 0,
        chunks: 0,
        entities: 0,
        relations: 0,
        candidate_facts: 0,
        parent_chunks: 0,
        child_chunks: 0,
    },
    config: {
        rag_enabled: true,
        lexical_enabled: true,
        semantic_enabled: true,
        graph_enabled: true,
        rerank_enabled: true,
        hyde_enabled: true,
        query_expansion_enabled: true,
        diversity_enabled: true,
        ocr_enabled: false,
        ocr_mode: 'auto',
        obsidian_ingestion_enabled: true,
    },
    ingestion_jobs: { total: 0, pending: 0, processing: 0, completed: 0, failed: 0 },
});

interface ProviderProfile {
    id: string;
    tenant_id: string;
    provider_type: string;
    provider_kind: string;
    display_name: string;
    base_url: string;
    model: string;
    config: Record<string, unknown>;
    has_api_key: boolean;
    secret_updated_at: string | null;
    is_active: boolean;
    readiness_status: string;
    readiness_checked_at: string | null;
    dimensions?: number;
    task_query?: string;
    task_passage?: string;
    top_n?: number;
    created_at: string;
    updated_at: string;
}

const providerProfiles: ProviderProfile[] = [];
let providerSequence = 0;
const activeProfileByKind = new Map<string, string>();
const configValues: Record<string, unknown> = {
    rag_llm_provider: 'default',
    rag_embed_provider: 'legacy',
    rag_semantic_chunking_preserve_tables: true,
    rag_memory_store_provider: 'postgres',
    rag_memory_compression_enabled: true,
    rag_mcp_enabled: true,
    rag_mcp_transport: 'http',
    rag_mcp_http_enabled: true,
    rag_mcp_http_path: '/mcp',
    rag_mcp_timeout_ms: 2500,
    rag_mcp_max_response_bytes: 65536,
    rag_llm_cost_routing_enabled: true,
    rag_llm_cheap_model: 'cheap-local',
    rag_llm_expensive_model: 'reasoning-local',
    rag_llm_cost_route_overrides: '{"chat":"cheap"}',
    rag_budget_llm_max_output_tokens: 512,
    rag_answer_streaming_enabled: true,
    rag_budget_enforcer_enabled: true,
    rag_runtime_provider_timeout_ms: 2500,
    rag_runtime_max_latency_ms: 5000,
    rag_runtime_audit_trail_enabled: true,
    rag_vault_governance_enabled: true,
    rag_observability_provider: 'db_otel',
    rag_retrieval_observability_export_enabled: true,
    rag_retrieval_observability_export_sinks: 'local,otel,langfuse',
    rag_retrieval_observability_export_service_name: 'triple-hybrid-rag',
    rag_retrieval_observability_export_environment: 'synthetic',
    langfuse_host: 'https://langfuse.example.test',
    langfuse_timeout: 5,
    langfuse_batch_size: 50,
    langfuse_flush_at: 10,
    langfuse_flush_interval: 1,
};

export function setStubConfigValue(key: string, value: unknown) {
    configValues[key] = value;
}

function providerListBody(kind?: string | null) {
    const profiles = kind
        ? providerProfiles.filter((profile) => profile.provider_kind === kind)
        : providerProfiles;
    return JSON.stringify({
        api_version: 'v1',
        tenant_id: currentTenantId,
        active_profile_id: kind ? activeProfileByKind.get(kind) ?? null : null,
        profiles,
        catalog: {},
        warnings: [],
    });
}

function configBody() {
    const embedOptions = [
        { value: 'legacy', label: 'Legacy embedding provider' },
        ...providerProfiles
            .filter((profile) => profile.provider_kind === 'embedding')
            .map((profile) => ({ value: profile.id, label: profile.display_name })),
    ];
    const llmOptions = [
        { value: 'default', label: 'Default LLM provider' },
        ...providerProfiles
            .filter((profile) => profile.provider_kind === 'llm')
            .map((profile) => ({ value: profile.id, label: profile.display_name })),
    ];
    return JSON.stringify({
        config: {
            rag_llm_provider: {
                value: configValues.rag_llm_provider,
                category: 'Provider Selection',
                type: 'string',
                description: 'Active LLM provider profile',
                options: llmOptions,
            },
            rag_embed_provider: {
                value: configValues.rag_embed_provider,
                category: 'Provider Selection',
                type: 'string',
                description: 'Active embedding provider profile',
                options: embedOptions,
            },
            rag_answer_streaming_enabled: {
                value: true,
                category: 'Feature Flags',
                type: 'boolean',
                description: 'Enable streaming answers',
            },
            rag_semantic_chunking_preserve_tables: {
                value: configValues.rag_semantic_chunking_preserve_tables,
                category: 'Chunking',
                type: 'boolean',
                description: 'Preserve extracted table structure during ingestion',
            },
            rag_graph_enabled: {
                value: true,
                category: 'Feature Flags',
                type: 'boolean',
                description: 'Enable graph retrieval',
            },
            rag_memory_store_provider: {
                value: configValues.rag_memory_store_provider,
                category: 'Memory',
                type: 'string',
                description: 'Active memory provider',
                options: [
                    { value: 'postgres', label: 'PostgreSQL memory store' },
                    { value: 'mem0', label: 'Mem0 memory store' },
                    { value: 'graphiti', label: 'Graphiti memory store' },
                ],
            },
            rag_memory_compression_enabled: {
                value: configValues.rag_memory_compression_enabled,
                category: 'Memory',
                type: 'boolean',
                description: 'Enable memory compression metadata',
            },
            rag_mcp_enabled: { value: configValues.rag_mcp_enabled, category: 'MCP', type: 'boolean', description: 'Enable MCP adapter', mutable: true },
            rag_mcp_transport: { value: configValues.rag_mcp_transport, category: 'MCP', type: 'string', description: 'MCP transport', mutable: true },
            rag_mcp_http_enabled: { value: configValues.rag_mcp_http_enabled, category: 'MCP', type: 'boolean', description: 'Enable MCP HTTP transport', mutable: true },
            rag_mcp_http_path: { value: configValues.rag_mcp_http_path, category: 'MCP', type: 'string', description: 'MCP HTTP path', mutable: true },
            rag_mcp_timeout_ms: { value: configValues.rag_mcp_timeout_ms, category: 'MCP', type: 'integer', description: 'MCP timeout', mutable: true },
            rag_mcp_max_response_bytes: { value: configValues.rag_mcp_max_response_bytes, category: 'MCP', type: 'integer', description: 'MCP max response bytes', mutable: true },
            rag_llm_cost_routing_enabled: { value: configValues.rag_llm_cost_routing_enabled, category: 'Provider Routing', type: 'boolean', description: 'Enable LLM cost routing', mutable: true },
            rag_llm_cheap_model: { value: configValues.rag_llm_cheap_model, category: 'Provider Routing', type: 'string', description: 'Cheap LLM model', mutable: true },
            rag_llm_expensive_model: { value: configValues.rag_llm_expensive_model, category: 'Provider Routing', type: 'string', description: 'Expensive LLM model', mutable: true },
            rag_llm_cost_route_overrides: { value: configValues.rag_llm_cost_route_overrides, category: 'Provider Routing', type: 'string', description: 'JSON operation-to-tier overrides', mutable: true },
            rag_budget_llm_max_output_tokens: { value: configValues.rag_budget_llm_max_output_tokens, category: 'Provider Routing', type: 'integer', description: 'LLM max output tokens', mutable: true },
            rag_budget_enforcer_enabled: { value: configValues.rag_budget_enforcer_enabled, category: 'Runtime Budgets', type: 'boolean', description: 'Enable budget enforcement', mutable: true },
            rag_runtime_provider_timeout_ms: { value: configValues.rag_runtime_provider_timeout_ms, category: 'Runtime Budgets', type: 'integer', description: 'Provider timeout', mutable: true },
            rag_runtime_max_latency_ms: { value: configValues.rag_runtime_max_latency_ms, category: 'Runtime Budgets', type: 'integer', description: 'Maximum workflow latency', mutable: true },
            rag_runtime_audit_trail_enabled: { value: configValues.rag_runtime_audit_trail_enabled, category: 'Observability', type: 'boolean', description: 'Enable runtime audit trail', mutable: true },
            rag_vault_governance_enabled: { value: configValues.rag_vault_governance_enabled, category: 'Vault', type: 'boolean', description: 'Enable vault governance', mutable: true },
            rag_observability_provider: { value: configValues.rag_observability_provider, category: 'Observability', type: 'string', description: 'Observability provider', mutable: true },
            rag_retrieval_observability_export_enabled: { value: configValues.rag_retrieval_observability_export_enabled, category: 'Observability', type: 'boolean', description: 'Enable retrieval observability exports', mutable: true },
            rag_retrieval_observability_export_sinks: { value: configValues.rag_retrieval_observability_export_sinks, category: 'Observability', type: 'string', description: 'Retrieval observability sinks', mutable: true },
            rag_retrieval_observability_export_service_name: { value: configValues.rag_retrieval_observability_export_service_name, category: 'Observability', type: 'string', description: 'Retrieval observability service name', mutable: true },
            rag_retrieval_observability_export_environment: { value: configValues.rag_retrieval_observability_export_environment, category: 'Observability', type: 'string', description: 'Retrieval observability environment', mutable: true },
            langfuse_host: { value: configValues.langfuse_host, category: 'Observability', type: 'string', description: 'Langfuse host', mutable: true },
            langfuse_timeout: { value: configValues.langfuse_timeout, category: 'Observability', type: 'float', description: 'Langfuse timeout', mutable: true },
            langfuse_batch_size: { value: configValues.langfuse_batch_size, category: 'Observability', type: 'integer', description: 'Langfuse batch size', mutable: true },
            langfuse_flush_at: { value: configValues.langfuse_flush_at, category: 'Observability', type: 'integer', description: 'Langfuse flush threshold', mutable: true },
            langfuse_flush_interval: { value: configValues.langfuse_flush_interval, category: 'Observability', type: 'float', description: 'Langfuse flush interval', mutable: true },
        },
        categories: ['Provider Selection', 'Feature Flags', 'Chunking', 'Memory', 'MCP', 'Provider Routing', 'Runtime Budgets', 'Observability', 'Vault'],
    });
}

function adminModelsBody() {
    return JSON.stringify({
        tenant_id: currentTenantId,
        models: [
            {
                id: 'llm',
                label: 'LLM Generation',
                provider_kind: 'llm',
                config_keys: ['rag_llm_provider'],
                values: { rag_llm_provider: configValues.rag_llm_provider },
                metadata: {},
                validation_status: 'ready',
            },
        ],
        audit_history: [],
        connection_attempted: false,
    });
}

function activeUser(): TestUser | null {
    return activeUserEmail ? (TEST_USERS.get(activeUserEmail) ?? null) : null;
}

function sessionBody() {
    const user = activeUser();
    const tenantId = user?.tenants.some((tenant) => tenant.id === currentTenantId)
        ? currentTenantId
        : user?.tenants[0]?.id ?? 'default';
    return JSON.stringify({
        session: {
            session_id: 'stubbed-session',
            tenant_id: tenantId,
            subject_id: user?.id ?? 'anonymous',
            state: { current_tenant: tenantId },
            metadata: { persistence: 'test' },
            last_trace_id: null,
            expires_at: null,
            created_at: '2026-01-01T00:00:00Z',
            updated_at: '2026-01-01T00:00:00Z',
        },
    });
}

/**
 * Register the common route stubs every spec needs to mount the dashboard
 * shell without a running backend. This MUST be called before `page.goto`.
 */
export async function stubCommonRoutes(page: Page): Promise<void> {
    providerProfiles.length = 0;
    activeProfileByKind.clear();
    configValues.rag_llm_provider = 'default';
    configValues.rag_embed_provider = 'legacy';
    configValues.rag_semantic_chunking_preserve_tables = true;
    configValues.rag_memory_store_provider = 'postgres';
    configValues.rag_memory_compression_enabled = true;
    configValues.rag_mcp_enabled = true;
    configValues.rag_mcp_transport = 'http';
    configValues.rag_mcp_http_enabled = true;
    configValues.rag_mcp_http_path = '/mcp';
    configValues.rag_mcp_timeout_ms = 2500;
    configValues.rag_mcp_max_response_bytes = 65536;
    configValues.rag_llm_cost_routing_enabled = true;
    configValues.rag_llm_cheap_model = 'cheap-local';
    configValues.rag_llm_expensive_model = 'reasoning-local';
    configValues.rag_llm_cost_route_overrides = '{"chat":"cheap"}';
    configValues.rag_budget_llm_max_output_tokens = 512;
    configValues.rag_answer_streaming_enabled = true;
    configValues.rag_budget_enforcer_enabled = true;
    configValues.rag_runtime_provider_timeout_ms = 2500;
    configValues.rag_runtime_max_latency_ms = 5000;
    configValues.rag_runtime_audit_trail_enabled = true;
    configValues.rag_vault_governance_enabled = true;
    configValues.langfuse_host = 'https://langfuse.example.test';
    configValues.langfuse_timeout = 5;
    resetDefaultUserSession();
    await page.route(/\/api\/metrics(?:\?.*)?$/, async (route) => {
        const tenantId = route.request().headers()['x-tenant-id'];
        const user = activeUser();
        if (user && user.tenants.length === 0 && !tenantId) {
            await route.fulfill({
                status: 403,
                contentType: 'application/json',
                body: JSON.stringify({ detail: 'tenant membership required' }),
            });
            return;
        }
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: METRICS_BODY,
        });
    });

    await page.route(/\/api\/database\/stats(?:\?.*)?$/, async (route) => {
        const tenantId = route.request().headers()['x-tenant-id'];
        const user = activeUser();
        const allowed = user?.tenants.some((tenant) => tenant.id === tenantId) ?? false;
        await route.fulfill({
            status: allowed ? 200 : 403,
            contentType: 'application/json',
            body: JSON.stringify(
                allowed
                    ? { database: JSON.parse(METRICS_BODY).database }
                    : { detail: 'tenant membership required' },
            ),
        });
    });

    await page.route(/\/api\/session\/current(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: sessionBody(),
        });
    });

    await page.route(/\/api\/sessions(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        if (request.method() === 'PATCH') {
            const payload = request.postDataJSON() as { state?: { current_tenant?: string } };
            if (payload.state?.current_tenant) {
                currentTenantId = payload.state.current_tenant;
            }
        }
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: sessionBody(),
        });
    });

    await page.route(/\/api\/auth\/me(?:\?.*)?$/, async (route) => {
        const user = activeUser();
        if (!user) {
            await route.fulfill({
                status: 401,
                contentType: 'application/json',
                body: JSON.stringify({ detail: 'not authenticated' }),
            });
            return;
        }
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                id: user.id,
                email: user.email,
                display_name: user.display_name,
                is_admin: user.is_admin,
                created_at: '2026-01-01T00:00:00Z',
                tenants: user.tenants,
            }),
        });
    });

    await page.route(/\/api\/auth\/login(?:\?.*)?$/, async (route) => {
        const payload = route.request().postDataJSON() as { email?: string; password?: string };
        const user = payload.email ? TEST_USERS.get(payload.email) : null;
        if (!user || user.password !== payload.password) {
            await route.fulfill({
                status: 401,
                contentType: 'application/json',
                body: JSON.stringify({ detail: 'Invalid email or password' }),
            });
            return;
        }
        activeUserEmail = user.email;
        currentTenantId = user.tenants[0]?.id ?? 'default';
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                session_id: 'stubbed-auth-session',
                user: {
                    id: user.id,
                    email: user.email,
                    display_name: user.display_name,
                    is_admin: user.is_admin,
                    created_at: '2026-01-01T00:00:00Z',
                },
                tenants: user.tenants,
            }),
        });
    });

    await page.route(/\/api\/auth\/logout(?:\?.*)?$/, async (route) => {
        activeUserEmail = null;
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({ status: 'ok' }),
        });
    });


    await page.route(/\/api\/health(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            headers: { 'x-request-id': 'req-fixture-operations' },
            body: JSON.stringify({ status: 'healthy', timestamp: '2026-01-01T00:00:00Z' }),
        });
    });

    await page.route(/\/api\/info(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                api_version: '2.0.0',
                rag_enabled: true,
                database_url: 'postgresql://[redacted]@localhost:55439/thr_completion',
                image_processing_mode: 'local',
                supported_formats: ['pdf', 'txt'],
            }),
        });
    });

    await page.route(/\/api\/tenants(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify(activeUser()?.tenants ?? []),
        });
    });

    await page.route(/\/api\/config(?:\/reload)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        if (request.method() === 'POST' && !request.url().includes('/reload')) {
            const payload = request.postDataJSON() as { updates?: Record<string, unknown> };
            for (const [key, value] of Object.entries(payload.updates ?? {})) {
                configValues[key] = value;
            }
        }
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: configBody(),
        });
    });

    await page.route(/\/v1\/llm-profiles(?:\/[^/?]+)*(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const profileId = parts[2] ? decodeURIComponent(parts[2]) : null;
        const action = parts[3] ?? null;

        if (request.method() === 'GET' && !profileId) {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: providerListBody(url.searchParams.get('kind')),
            });
            return;
        }

        if (request.method() === 'POST' && !profileId) {
            const payload = request.postDataJSON() as Partial<ProviderProfile>;
            const now = '2026-01-01T00:00:00Z';
            const profile: ProviderProfile = {
                id: `provider-${++providerSequence}`,
                tenant_id: currentTenantId,
                provider_type: payload.provider_type ?? 'openai_compatible',
                provider_kind: payload.provider_kind ?? 'llm',
                display_name: payload.display_name ?? `Provider ${providerSequence}`,
                base_url: payload.base_url ?? 'https://api.example.com/v1',
                model: payload.model ?? 'model-name',
                config: payload.config ?? {},
                has_api_key: Boolean((payload as { api_key?: string }).api_key),
                secret_updated_at: (payload as { api_key?: string }).api_key ? now : null,
                is_active: false,
                readiness_status: 'not_ready',
                readiness_checked_at: null,
                dimensions: payload.dimensions,
                task_query: payload.task_query,
                task_passage: payload.task_passage,
                top_n: payload.top_n,
                created_at: now,
                updated_at: now,
            };
            providerProfiles.push(profile);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(profile) });
            return;
        }

        const profile = providerProfiles.find((item) => item.id === profileId);
        if (!profile) {
            await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) });
            return;
        }

        if (request.method() === 'DELETE') {
            const index = providerProfiles.indexOf(profile);
            providerProfiles.splice(index, 1);
            if (activeProfileByKind.get(profile.provider_kind) === profile.id) {
                activeProfileByKind.delete(profile.provider_kind);
            }
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ deleted: true, active_profile_id: null }) });
            return;
        }

        if (request.method() === 'POST' && action === 'readiness') {
            profile.readiness_status = 'ready';
            profile.readiness_checked_at = '2026-01-01T00:00:00Z';
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    profile_id: profile.id,
                    readiness_status: profile.readiness_status,
                    readiness_checked_at: profile.readiness_checked_at,
                    readiness: {
                        ready: true,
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
                            { condition: 'Configured', status: true, detail: 'Configured for test' },
                            { condition: 'Ready', status: true, detail: 'Synthetic provider is ready' },
                        ],
                        connection_attempted: false,
                        warnings: ['Synthetic readiness result'],
                    },
                }),
            });
            return;
        }

        if (request.method() === 'POST' && action === 'activate') {
            for (const item of providerProfiles.filter((entry) => entry.provider_kind === profile.provider_kind)) {
                item.is_active = item.id === profile.id;
            }
            activeProfileByKind.set(profile.provider_kind, profile.id);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(profile) });
            return;
        }

        if (request.method() === 'POST' && action === 'deactivate') {
            profile.is_active = false;
            activeProfileByKind.delete(profile.provider_kind);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(profile) });
            return;
        }

        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(profile) });
    });

    await page.route(/\/v1\/providers\/structured-output(?:\?.*)?$/, async (route) => {
        const request = route.request();
        if (request.method() !== 'POST') {
            await route.fulfill({ status: 405, contentType: 'application/json', body: JSON.stringify({ detail: 'method not allowed' }) });
            return;
        }
        const payload = request.postDataJSON() as {
            prompt?: string;
            json_schema?: Record<string, unknown>;
            max_output_tokens?: number;
            base_url?: string;
            api_key?: string;
        };
        if ('base_url' in payload || 'api_key' in payload) {
            await route.fulfill({ status: 400, contentType: 'application/json', body: JSON.stringify({ detail: 'client must not send provider secrets or endpoints' }) });
            return;
        }
        if (!payload.prompt?.trim() || payload.prompt.includes('backend validation error')) {
            await route.fulfill({
                status: 422,
                contentType: 'application/json',
                body: JSON.stringify({ detail: { reason: 'invalid_structured_output_request', field: 'prompt' } }),
            });
            return;
        }
        if (!payload.json_schema || typeof payload.json_schema !== 'object' || Array.isArray(payload.json_schema)) {
            await route.fulfill({
                status: 422,
                contentType: 'application/json',
                body: JSON.stringify({ detail: { reason: 'invalid_structured_output_schema' } }),
            });
            return;
        }
        if (payload.prompt.includes('slow structured output')) {
            await new Promise((resolve) => setTimeout(resolve, 5000));
        }
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                provider: 'ollama',
                model: 'qwen2.5:1.5b',
                output: { answer: `structured:${currentTenantId}:${payload.prompt.slice(0, 24)}` },
                validation: { schema_valid: true, output_valid: true },
            }),
        });
    });

    await page.route(/\/v1\/admin\/models(?:\/[^/?]+)*(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        if (request.method() === 'POST' && url.pathname.endsWith('/validate')) {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    validation: {
                        valid: true,
                        errors: {},
                        warnings: [],
                        connection_attempted: false,
                        checked_without_lifecycle: true,
                    },
                }),
            });
            return;
        }
        await route.fulfill({ status: 200, contentType: 'application/json', body: adminModelsBody() });
    });


    const memoryRecords: Array<Record<string, unknown>> = [
        {
            memory_id: 'mem-existing',
            tenant_id: currentTenantId,
            subject_id: activeUser()?.id ?? 'user-test-example-com',
            text: 'Existing tenant memory with preserved compression metadata.',
            evidence_links: [],
            metadata: { source: 'fixture' },
            scope: 'user',
            status: 'active',
            fact_key: 'fixture.memory',
            fact_value: null,
            session_id: 'stubbed-session',
            agent_id: 'researcher',
            source_trace_id: 'trace-memory',
            confidence: 0.91,
            created_at: '2026-01-01T00:00:00Z',
            updated_at: '2026-01-01T00:00:00Z',
            expires_at: null,
            deleted_at: null,
            compression: { strategy: 'summary', token_count: 12 },
            contradiction: {},
            retention: {},
        },
    ];

    function memoryBody(extra: Record<string, unknown> = {}) {
        return JSON.stringify({
            provider: configValues.rag_memory_store_provider,
            tenant_id: currentTenantId,
            subject_id: activeUser()?.id ?? 'user-test-example-com',
            compression_enabled: configValues.rag_memory_compression_enabled === true,
            memories: memoryRecords,
            ...extra,
        });
    }

    await page.route(/\/v1\/memory(?:\/[^/?]+)*(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const memoryId = parts[2] ? decodeURIComponent(parts[2]) : null;
        if (request.method() === 'GET' && url.pathname.endsWith('/export')) {
            await route.fulfill({ status: 200, contentType: 'application/json', body: memoryBody() });
            return;
        }
        if (request.method() === 'POST' && url.pathname.endsWith('/search')) {
            const payload = request.postDataJSON() as { query?: string };
            const query = (payload.query || '').toLowerCase();
            const filtered = query
                ? memoryRecords.filter((item) => String(item.text).toLowerCase().includes(query))
                : memoryRecords;
            await route.fulfill({ status: 200, contentType: 'application/json', body: memoryBody({ memories: filtered }) });
            return;
        }
        if (request.method() === 'POST' && !memoryId) {
            const payload = request.postDataJSON() as Record<string, unknown>;
            if (!payload.text) {
                await route.fulfill({ status: 422, contentType: 'application/json', body: JSON.stringify({ detail: 'text required' }) });
                return;
            }
            const record = {
                memory_id: String(payload.memory_id || `mem-${memoryRecords.length + 1}`),
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                text: String(payload.text),
                evidence_links: [],
                metadata: (payload.metadata as Record<string, unknown>) || {},
                scope: String(payload.scope || 'user'),
                status: String(payload.status || 'active'),
                fact_key: null,
                fact_value: null,
                session_id: null,
                agent_id: null,
                source_trace_id: null,
                confidence: Number(payload.confidence || 1),
                created_at: '2026-01-01T00:00:00Z',
                updated_at: '2026-01-01T00:00:00Z',
                expires_at: null,
                deleted_at: null,
                compression: (payload.compression as Record<string, unknown>) || {},
                contradiction: {},
                retention: {},
            };
            memoryRecords.unshift(record);
            await route.fulfill({ status: 201, contentType: 'application/json', body: memoryBody({ memory: record }) });
            return;
        }
        if (request.method() === 'DELETE' && memoryId) {
            const index = memoryRecords.findIndex((item) => item.memory_id === memoryId);
            if (index >= 0) memoryRecords.splice(index, 1);
            await route.fulfill({ status: 200, contentType: 'application/json', body: memoryBody({ deleted: index >= 0 ? 1 : 0 }) });
            return;
        }
        await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) });
    });

    await page.route(/\/api\/graph\/data(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                nodes: [{ id: 'entity-1', name: 'Alpha', type: 'CONCEPT', mentions: 2 }],
                edges: [],
                stats: { total_nodes: 1, total_edges: 0, entity_types: ['CONCEPT'] },
            }),
        });
    });

    await page.route(/\/api\/graph\/entity\/[^/?]+(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                entity: { id: 'entity-1', name: 'Alpha', type: 'CONCEPT', tenant_id: currentTenantId },
                mentions: [],
                relations: { outgoing: [], incoming: [] },
                stats: { mention_count: 0, outgoing_relations: 0, incoming_relations: 0 },
            }),
        });
    });


    await page.route(/\/v1\/analytics\/runs(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const runId = parts[3] ? decodeURIComponent(parts[3]) : null;
        if (request.method() === 'GET' && !runId) {
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ tenant_id: currentTenantId, runs: [] }) });
            return;
        }
        await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Analytics run not found' }) });
    });


    const workflowJobs = new Map<string, Record<string, unknown>>([
        ['workflow-fixture-1', {
            job_id: 'workflow-fixture-1',
            tenant_id: currentTenantId,
            workflow_name: 'cold_path',
            status: 'failed',
            active_step: 'execute',
            completed_steps: [],
            attempts: { execute: 1 },
            error: 'fixture failure',
            max_attempts: 3,
            terminal: true,
            checkpoint_version: 1,
            payload: { source: 'fixture' },
            metadata: { subject_id: activeUser()?.id ?? 'user-test-example-com' },
        }],
    ]);

    function workflowResponse(extra: Record<string, unknown>) {
        return JSON.stringify({
            tenant_id: currentTenantId,
            subject_id: activeUser()?.id ?? 'user-test-example-com',
            ...extra,
        });
    }

    await page.route(/\/v1\/workflows\/status(?:\?.*)?$/, async (route) => {
        const verify = new URL(route.request().url()).searchParams.get('verify') === 'true';
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: workflowResponse({
                status: {
                    provider: 'db',
                    workflow_database: { source: 'database_url', configured: true, separate_database_configured: false, redacted_url: 'postgresql://[redacted]@localhost/thr' },
                    durable_store_configured: true,
                    temporal_configured: false,
                    temporal_sdk_available: false,
                    temporal_namespace: 'default',
                    temporal_task_queue: 'triple-hybrid-rag',
                    verified_connection: verify,
                    verified_isolation: false,
                    verification_error_type: null,
                    job_count: workflowJobs.size,
                },
            }),
        });
    });

    await page.route(/\/v1\/workflows\/jobs(?:\/[^/?]+)?(?:\/(?:cancel|retry))?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const parts = new URL(request.url()).pathname.split('/').filter(Boolean);
        const jobId = parts[3] ? decodeURIComponent(parts[3]) : null;
        const action = parts[4] || null;
        if (request.method() === 'GET' && !jobId) {
            await route.fulfill({ status: 200, contentType: 'application/json', body: workflowResponse({ jobs: Array.from(workflowJobs.values()) }) });
            return;
        }
        if (request.method() === 'POST' && !jobId) {
            const payload = request.postDataJSON() as { workflow_name?: string; steps?: string[]; job_id?: string; payload?: Record<string, unknown>; metadata?: Record<string, unknown> };
            const id = payload.job_id || `workflow-${workflowJobs.size + 1}`;
            const job = {
                job_id: id,
                tenant_id: currentTenantId,
                workflow_name: payload.workflow_name || 'cold_path',
                status: 'pending',
                active_step: payload.steps?.[0] || 'execute',
                completed_steps: [],
                attempts: {},
                error: null,
                max_attempts: 3,
                terminal: false,
                checkpoint_version: 1,
                payload: payload.payload || {},
                metadata: payload.metadata || {},
            };
            workflowJobs.set(id, job);
            await route.fulfill({ status: 201, contentType: 'application/json', body: workflowResponse({ job }) });
            return;
        }
        const job = jobId ? workflowJobs.get(jobId) : null;
        if (!job || !jobId) {
            await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Workflow job not found' }) });
            return;
        }
        if (request.method() === 'POST' && action === 'retry') {
            job.status = 'pending';
            job.error = null;
            job.terminal = false;
            workflowJobs.set(jobId, job);
            await route.fulfill({ status: 200, contentType: 'application/json', body: workflowResponse({ job }) });
            return;
        }
        if (request.method() === 'POST' && action === 'cancel') {
            job.status = 'cancelled';
            job.error = 'operator request';
            job.terminal = true;
            workflowJobs.set(jobId, job);
            await route.fulfill({ status: 200, contentType: 'application/json', body: workflowResponse({ job }) });
            return;
        }
        await route.fulfill({ status: 200, contentType: 'application/json', body: workflowResponse({ job }) });
    });

    await page.route(/\/v1\/security\/redaction\/preview(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const payload = request.postDataJSON() as { payload?: Record<string, unknown> };
        const body = payload.payload ?? {};
        const redacted = Object.fromEntries(Object.entries(body).map(([key, value]) => {
            const lower = key.toLowerCase();
            if (lower.includes('key') || lower.includes('secret') || lower.includes('token') || lower.includes('path')) {
                return [key, '[redacted]'];
            }
            return [key, value];
        }));
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                redacted,
                policy: { secrets: true, sensitive_text: true, absolute_paths: true, urls: true },
            }),
        });
    });

    await page.route(/\/v1\/mcp\/status(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                enabled: true,
                transport: 'http',
                path: '/mcp',
                read_only: true,
                mounted: true,
            }),
        });
    });

    await page.route(/\/v1\/security\/tls\/status(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                https_enabled: true,
                cert_present: true,
                cert_source: 'fixture',
            }),
        });
    });

    await page.route(/\/v1\/admin\/rate-limit\/status(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                enabled: true,
                limit: 120,
                remaining: 119,
                reset_at: '2026-01-01T00:01:00Z',
                bucket: `tenant:${currentTenantId}`,
            }),
        });
    });

    await page.route(/\/v1\/agents\/dual-platform\/platforms(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                enabled: true,
                platforms: ['planner', 'critic'],
            }),
        });
    });

    await page.route(/\/v1\/agents\/dual-platform\/runs(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const payload = request.postDataJSON() as { tasks?: Array<{ task_id?: string; platform?: string; objective?: string }> };
        const tasks = payload.tasks ?? [];
        const objective = tasks.map((task) => task.objective ?? '').join(' ');
        if (objective.includes('malformed fixture result')) {
            await route.fulfill({
                status: 201,
                contentType: 'application/json',
                body: JSON.stringify({
                    tenant_id: currentTenantId,
                    subject_id: activeUser()?.id ?? 'user-test-example-com',
                    result: { success: true, results: [] },
                }),
            });
            return;
        }
        if (objective.includes('null error fixture result')) {
            await route.fulfill({
                status: 201,
                contentType: 'application/json',
                body: JSON.stringify({
                    tenant_id: currentTenantId,
                    subject_id: activeUser()?.id ?? 'user-test-example-com',
                    result: {
                        success: false,
                        results: [{ task_id: tasks[0]?.task_id, platform: tasks[0]?.platform ?? 'planner', success: false, error: null }],
                        memory_entries: [],
                        log_entries: [],
                        metadata: { task_count: tasks.length },
                    },
                }),
            });
            return;
        }
        const results = tasks.map((task) => ({
            task_id: task.task_id,
            platform: task.platform,
            success: task.platform !== 'critic',
            error: task.platform === 'critic' ? 'fixture critic platform failure' : null,
            output: task.platform === 'critic' ? null : { summary: 'fixture platform completed' },
            metadata: { objective_length: task.objective?.length ?? 0 },
        }));
        await route.fulfill({
            status: 201,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                result: {
                    success: results.every((task) => task.success),
                    results,
                    memory_entries: [],
                    log_entries: [],
                    metadata: { task_count: tasks.length },
                },
            }),
        });
    });

    await page.route(/\/v1\/observability\/langfuse\/report(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                provider: 'langfuse',
                report: {
                    trace_count: 2,
                    span_count: 4,
                    latest_trace_id: 'trace-fixture',
                },
                network_checked: false,
                external_export_attempted: false,
            }),
        });
    });

    await page.route(/\/v1\/observability\/langfuse\/export-preview(?:\?.*)?$/, async (route) => {
        const payload = route.request().postDataJSON() as { payload_type?: string; payload?: Record<string, unknown> };
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                provider: 'langfuse',
                payload_type: payload.payload_type ?? 'trace',
                configured: true,
                sdk_available: true,
                would_export: true,
                delivery_verified: false,
                network_checked: false,
                external_export_attempted: false,
                payload_hash: 'sha256:langfuse-preview-fixture',
                redacted_payload: {
                    tenant_id: currentTenantId,
                    payload_type: payload.payload_type ?? 'trace',
                    payload: { ...(payload.payload ?? {}), api_key: '[redacted]' },
                },
            }),
        });
    });

    await page.route(/\/v1\/vault-governance\/policy(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                enabled: true,
                policy: {
                    check_links: true,
                    check_frontmatter: true,
                    required_frontmatter: ['tenant_id', 'source'],
                },
            }),
        });
    });

    const vaultReports: Array<Record<string, unknown>> = [
        {
            report_id: 'vault-governance-report:pass:fixture',
            tenant_id: currentTenantId,
            subject_id: activeUser()?.id ?? 'user-test-example-com',
            outcome: 'pass',
            source: 'configured_vault',
            persisted: true,
            action_version: 'vault-governance-api.v1',
            created_at: '2026-01-01T00:00:00Z',
            request: { source: 'configured_vault', collection: 'general' },
            report: { passed: true, status: 'pass', summary: { total_issues: 0, issues_by_type: {} } },
        },
    ];

    await page.route(/\/v1\/vault-governance\/reports(?:\?.*)?$/, async (route) => {
        const request = route.request();
        if (request.method() === 'GET') {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ reports: vaultReports.map((report) => ({ ...report, tenant_id: currentTenantId })) }),
            });
            return;
        }
        const payload = request.postDataJSON() as {
            source?: string;
            materialize?: boolean;
            rules?: Record<string, unknown>;
        };
        const report = {
            tenant_id: currentTenantId,
            enabled: true,
            source: payload.source ?? 'configured_vault',
            materialized: payload.materialize ? { created: true } : null,
            vault: { tenant_id: currentTenantId },
            report_id: `vault-governance-report:pass:${vaultReports.length + 1}`,
            action_version: 'vault-governance-api.v1',
            persisted: true,
            subject_id: activeUser()?.id ?? 'user-test-example-com',
            report: {
                passed: true,
                status: 'pass',
                rules_applied: Object.keys(payload.rules ?? {}),
                violations: {},
                summary: { total_issues: 0, issues_by_type: {} },
            },
        };
        vaultReports.unshift({
            report_id: report.report_id,
            tenant_id: currentTenantId,
            subject_id: report.subject_id,
            outcome: 'pass',
            source: report.source,
            persisted: true,
            action_version: report.action_version,
            request: { source: report.source, collection: 'general' },
            report: report.report,
        });
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify(report),
        });
    });

    await page.route(/\/v1\/vault-governance\/reports\/[^/?]+(?:\?.*)?$/, async (route) => {
        const reportId = decodeURIComponent(new URL(route.request().url()).pathname.split('/').pop() ?? '');
        const report = vaultReports.find((item) => item.report_id === reportId);
        await route.fulfill({
            status: report ? 200 : 404,
            contentType: 'application/json',
            body: JSON.stringify(report ? { report, reloaded: true } : { detail: 'Vault governance report not found' }),
        });
    });

    let dockerRuntimeStatus = 'healthy';
    function dockerRuntimeBody() {
        return {
            api_version: 'v1',
            managed: true,
            allowed_operations: ['status', 'drain', 'resume'],
            managed_roles: ['graph', 'ingestion', 'retrieval'],
            docker_runtime: {
                status: dockerRuntimeStatus,
                docker_available: true,
                worker_count: 3,
                healthy_count: dockerRuntimeStatus === 'healthy' ? 3 : 2,
                accepting_count: dockerRuntimeStatus === 'healthy' ? 3 : 0,
            },
        };
    }

    await page.route(/\/v1\/admin\/docker\/status(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify(dockerRuntimeBody()),
        });
    });

    await page.route(/\/v1\/admin\/docker\/(?:drain|resume)(?:\?.*)?$/, async (route) => {
        dockerRuntimeStatus = route.request().url().includes('/drain') ? 'drained' : 'healthy';
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify(dockerRuntimeBody()),
        });
    });

    function providerConfigBody() {
        return JSON.stringify({
            api_version: 'v1',
            tenant_id: currentTenantId,
            lifecycle_controls: { start: false, stop: false, restart: false },
            providers: {
                llm: {
                    selected: String(configValues.rag_llm_provider || 'ollama'),
                    options: [
                        {
                            provider_name: String(configValues.rag_llm_provider || 'ollama'),
                            status: 'available',
                            selected: true,
                            configuration: {
                                provider: configValues.rag_llm_provider || 'ollama',
                                endpoint_url: 'http://127.0.0.1:11435/v1',
                                model: configValues.rag_llm_cheap_model,
                            },
                            capabilities: { requires_configuration: false, requires_network: false, test_only: false },
                            readiness: { status: 'ready', ready: true, connection_attempted: false },
                        },
                    ],
                },
                observability: {
                    selected: 'db_otel',
                    options: [
                        {
                            provider_name: 'db_otel',
                            status: 'ready',
                            selected: true,
                            configuration: { provider: 'db_otel' },
                            capabilities: { requires_configuration: false, requires_network: false, test_only: false },
                            readiness: { status: 'ready', ready: true },
                        },
                        {
                            provider_name: 'langfuse',
                            status: 'available',
                            selected: false,
                            configuration: { provider: 'langfuse', endpoint_url: configValues.langfuse_host, api_key: '[redacted]' },
                            capabilities: { requires_configuration: true, requires_network: true, test_only: false },
                            readiness: { status: 'not_ready', ready: false },
                        },
                    ],
                },
            },
        });
    }

    await page.route(/\/v1\/providers\/config(?:\?.*)?$/, async (route) => {
        await route.fulfill({ status: 200, contentType: 'application/json', body: providerConfigBody() });
    });

    let workersDrained = false;
    function workersBody() {
        return JSON.stringify({
            api_version: 'v1',
            workers_runtime: {
                status: workersDrained ? 'drained' : 'healthy',
                checked_at: '2026-01-01T00:00:00Z',
                workers: [],
                errors: [],
                metadata: {
                    runtime: 'docker',
                    docker_available: true,
                    worker_count: 2,
                    running_count: 2,
                    healthy_count: 2,
                    accepting_count: workersDrained ? 0 : 2,
                    drained_count: workersDrained ? 2 : 0,
                    last_checked_at: '2026-01-01T00:00:00Z',
                },
            },
        });
    }

    await page.route(/\/v1\/admin\/workers(?:\/(?:drain|resume))?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        if (request.method() === 'POST' && request.url().includes('/drain')) workersDrained = true;
        if (request.method() === 'POST' && request.url().includes('/resume')) workersDrained = false;
        await route.fulfill({ status: 200, contentType: 'application/json', body: workersBody() });
    });

    const governanceReports: Array<Record<string, unknown>> = [
        {
            contract: 'governance.api.report.v1',
            action_version: 'governance-api.v1',
            report_id: 'governance-report:lint:fixture',
            tenant_id: currentTenantId,
            subject_id: activeUser()?.id ?? 'user-test-example-com',
            outcome: 'pass',
            created_at: '2026-01-01T00:00:00Z',
            report: {
                command: 'lint',
                status: 'pass',
                tenant: currentTenantId,
                collection: 'general',
                summary: { passed: true, finding_count: 0, error_count: 0, warning_count: 0, message: 'governance lint checks passed' },
                findings: [],
                dependencies: [{ name: 'postgres', type: 'database', available: true, read_only: true }],
                metadata: { api_contract: 'governance.api.report.v1', read_only: true },
            },
        },
    ];

    await page.route(/\/v1\/governance\/commands(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                commands: ['doctor', 'graph-check', 'lint', 'provenance-check'],
                framework_commands: ['doctor', 'lint', 'graph-check', 'provenance-check'],
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                action_version: 'governance-api.v1',
                read_only_checks: true,
                shell_subprocess_invoked: false,
            }),
        });
    });

    await page.route(/\/v1\/governance\/reports(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const reportId = parts[3] ? decodeURIComponent(parts[3]) : null;
        if (request.method() === 'POST') {
            const payload = request.postDataJSON() as { command?: string; collection?: string };
            if (!payload.command) {
                await route.fulfill({ status: 422, contentType: 'application/json', body: JSON.stringify({ detail: 'Unknown governance command' }) });
                return;
            }
            const report = {
                command: payload.command,
                status: payload.command === 'graph-check' ? 'fail' : 'pass',
                tenant: currentTenantId,
                collection: payload.collection || 'general',
                summary: {
                    passed: payload.command !== 'graph-check',
                    finding_count: payload.command === 'graph-check' ? 1 : 0,
                    error_count: payload.command === 'graph-check' ? 1 : 0,
                    warning_count: 0,
                    message: payload.command === 'graph-check' ? 'graph integrity checks found findings' : `${payload.command} checks passed`,
                },
                findings: payload.command === 'graph-check' ? [{ severity: 'error', code: 'orphan_relation', message: 'Orphan graph relation found' }] : [],
                dependencies: [{ name: 'postgres', type: 'database', available: true, read_only: true }],
                metadata: { api_contract: 'governance.api.report.v1', read_only: true },
            };
            const stored = {
                contract: 'governance.api.report.v1',
                action_version: 'governance-api.v1',
                report_id: `governance-report:${payload.command}:new`,
                tenant_id: currentTenantId,
                subject_id: activeUser()?.id ?? 'user-test-example-com',
                outcome: report.status,
                created_at: '2026-01-01T00:00:01Z',
                report,
            };
            governanceReports.unshift(stored);
            await route.fulfill({
                status: 201,
                contentType: 'application/json',
                body: JSON.stringify({
                    report_id: stored.report_id,
                    tenant_id: currentTenantId,
                    subject_id: stored.subject_id,
                    action_version: 'governance-api.v1',
                    persisted: true,
                    report,
                }),
            });
            return;
        }
        if (request.method() === 'GET' && reportId) {
            const report = governanceReports.find((item) => item.report_id === reportId);
            await route.fulfill({
                status: report ? 200 : 404,
                contentType: 'application/json',
                body: JSON.stringify(report ? { report, reloaded: true } : { detail: 'Governance report not found' }),
            });
            return;
        }
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ reports: governanceReports }) });
    });

    await page.route(/\/v1\/agents\/tools(?:\?.*)?$/, async (route) => {
        const url = new URL(route.request().url());
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                tenant_id: currentTenantId,
                tools: [
                    {
                        name: 'hybrid_search',
                        description: `Search ${url.searchParams.get('collection') || 'general'} evidence across retrieval indexes.`,
                        schema: { type: 'object', properties: { query: { type: 'string' } } },
                        policy: { enabled: true, requires_confirmation: false },
                        available: true,
                        unavailable_reason: null,
                    },
                    {
                        name: 'code_review',
                        description: 'Analyze a submitted code bundle.',
                        schema: { type: 'object', properties: { source_id: { type: 'string' } } },
                        policy: { enabled: true, requires_confirmation: true },
                        available: false,
                        unavailable_reason: 'dependency unavailable: code indexer is not configured',
                    },
                ],
            }),
        });
    });

    const adversarialJobs = new Map<string, Record<string, unknown>>();
    await page.route(/\/v1\/agents\/adversarial(?:\/[^/?]+)?(?:\/resume)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const jobId = parts[3] ? decodeURIComponent(parts[3]) : null;
        const isResume = parts[4] === 'resume';

        if (request.method() === 'POST' && !jobId) {
            const payload = request.postDataJSON() as {
                query?: string;
                collection?: string;
                job_id?: string;
                idempotency_key?: string;
            };
            if (!payload.query) {
                await route.fulfill({ status: 422, contentType: 'application/json', body: JSON.stringify({ detail: 'query required' }) });
                return;
            }
            const resolvedJobId = payload.job_id || 'adversarial-job-1';
            const body = {
                api_version: 'v1',
                tenant_id: currentTenantId,
                job: {
                    job_id: resolvedJobId,
                    tenant_id: currentTenantId,
                    workflow_name: 'adversarial_synthesis',
                    status: 'failed',
                    active_step: 'bridge',
                    completed_steps: ['present', 'challenge'],
                },
                result: {
                    query: payload.query,
                    answer: '',
                    steps: [
                        { phase: 'present', content: 'Presented claim context', success: true, metadata: {} },
                        { phase: 'challenge', content: 'Generated opposing evidence', success: true, metadata: {} },
                        { phase: 'bridge', content: 'Bridge phase failed before synthesis', success: false, metadata: { source: 'mock_failure' } },
                    ],
                    claims: [{ claim: 'Primary answer needs challenge' }],
                    evidence: [{ text: 'Caller supplied evidence', source: 'mock' }],
                    counterarguments: [{ argument: 'A plausible counterargument from tenant evidence' }],
                    uncertainty: [{ message: 'Synthesis was not completed before resume' }],
                    metadata: { protocol: 'present_challenge_bridge_synthesize', verified: false, phase_count: 3 },
                },
                metadata: {
                    subject_id: activeUser()?.id ?? 'user-test-example-com',
                    collection: payload.collection || 'general',
                    idempotency_key: payload.idempotency_key || null,
                    checkpoint_count: 3,
                },
                error: 'bridge phase failed',
            };
            adversarialJobs.set(resolvedJobId, body);
            await route.fulfill({ status: 201, contentType: 'application/json', body: JSON.stringify(body) });
            return;
        }

        if (request.method() === 'GET' && jobId && !isResume) {
            const body = adversarialJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Adversarial job not found' }) });
                return;
            }
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
            return;
        }

        if (request.method() === 'POST' && jobId && isResume) {
            const body = adversarialJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Adversarial job not found' }) });
                return;
            }
            const result = body.result as Record<string, unknown>;
            const completed = {
                ...body,
                job: { ...(body.job as Record<string, unknown>), status: 'completed', active_step: null, completed_steps: ['present', 'challenge', 'bridge', 'synthesize'] },
                result: {
                    ...result,
                    answer: 'Final synthesis after resume',
                    steps: [
                        ...((result.steps as Record<string, unknown>[]) || []),
                        { phase: 'synthesize', content: 'Final synthesis after resume', success: true, metadata: {} },
                    ],
                    metadata: { protocol: 'present_challenge_bridge_synthesize', verified: false, phase_count: 4 },
                },
                metadata: { ...(body.metadata as Record<string, unknown>), checkpoint_count: 4 },
                error: null,
            };
            adversarialJobs.set(jobId, completed);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(completed) });
            return;
        }

        await route.fulfill({ status: 405, contentType: 'application/json', body: JSON.stringify({ detail: 'method not allowed' }) });
    });

    await page.route(/\/v1\/agents\/budget\/current(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 404,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'Current budget session has not been resolved for this request' }),
        });
    });

    const loopJobs = new Map<string, Record<string, unknown>>();
    await page.route(/\/v1\/agents\/loop(?:\/[^/?]+)?(?:\/(?:resume|stop))?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const jobId = parts[3] ? decodeURIComponent(parts[3]) : null;
        const action = parts[4] || null;

        if (request.method() === 'POST' && !jobId) {
            const payload = request.postDataJSON() as {
                objectives?: string[];
                collection?: string;
                job_id?: string;
                idempotency_key?: string;
                max_iterations?: number;
            };
            if (!payload.objectives?.length) {
                await route.fulfill({ status: 422, contentType: 'application/json', body: JSON.stringify({ detail: 'at least one objective is required' }) });
                return;
            }
            const resolvedJobId = payload.job_id || 'loop-job-1';
            const maxIterations = payload.max_iterations || 1;
            const body = {
                api_version: 'v1',
                tenant_id: currentTenantId,
                job: {
                    job_id: resolvedJobId,
                    tenant_id: currentTenantId,
                    workflow_name: 'autonomous_orchestration_loop',
                    status: 'running',
                    active_step: 'loop_iteration_1',
                    completed_steps: ['loop_iteration_1'],
                },
                result: {
                    success: false,
                    results: [{ summary: `Processed ${payload.objectives[0]}`, iteration: 1 }],
                    queue: payload.objectives.map((objective, index) => ({ objective, position: index })),
                    status: { budget_remaining: Math.max(0, maxIterations - 1), max_iterations: maxIterations },
                },
                metadata: {
                    subject_id: activeUser()?.id ?? 'user-test-example-com',
                    collection: payload.collection || 'general',
                    idempotency_key: payload.idempotency_key || null,
                    checkpoint_count: 1,
                    max_iterations: maxIterations,
                },
                error: null,
            };
            loopJobs.set(resolvedJobId, body);
            await route.fulfill({ status: 201, contentType: 'application/json', body: JSON.stringify(body) });
            return;
        }

        if (request.method() === 'GET' && jobId && !action) {
            const body = loopJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Orchestration job not found' }) });
                return;
            }
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
            return;
        }

        if (request.method() === 'POST' && jobId && action === 'resume') {
            const body = loopJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Orchestration job not found' }) });
                return;
            }
            const metadata = body.metadata as Record<string, unknown>;
            const completed = {
                ...body,
                job: { ...(body.job as Record<string, unknown>), status: 'completed', active_step: null, completed_steps: ['loop_iteration_1', 'loop_iteration_2'] },
                result: {
                    ...(body.result as Record<string, unknown>),
                    success: true,
                    results: [
                        ...(((body.result as Record<string, unknown>).results as Record<string, unknown>[]) || []),
                        { summary: 'Loop completed after resume', iteration: 2 },
                    ],
                    status: { budget_remaining: 0, max_iterations: metadata.max_iterations || 2 },
                },
                metadata: { ...metadata, checkpoint_count: 2 },
                error: null,
            };
            loopJobs.set(jobId, completed);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(completed) });
            return;
        }

        if (request.method() === 'POST' && jobId && action === 'stop') {
            const body = loopJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Orchestration job not found' }) });
                return;
            }
            const cancelled = {
                ...body,
                job: { ...(body.job as Record<string, unknown>), status: 'cancelled', active_step: null },
                error: null,
                reason: 'stopped',
            };
            loopJobs.set(jobId, cancelled);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(cancelled) });
            return;
        }

        await route.fulfill({ status: 405, contentType: 'application/json', body: JSON.stringify({ detail: 'method not allowed' }) });
    });

    const workforceJobs = new Map<string, Record<string, unknown>>();
    await page.route(/\/v1\/agents\/workforce(?:\/[^/?]+)?(?:\/resume)?(?:\?.*)?$/, async (route) => {
        const request = route.request();
        const url = new URL(request.url());
        const parts = url.pathname.split('/').filter(Boolean);
        const jobId = parts[3] ? decodeURIComponent(parts[3]) : null;
        const isResume = parts[4] === 'resume';

        if (request.method() === 'POST' && !jobId) {
            const payload = request.postDataJSON() as {
                tasks?: Array<{ task_id?: string; task_type?: string; objective?: string; content?: string }>;
                collection?: string;
                job_id?: string;
                idempotency_key?: string;
            };
            const task = payload.tasks?.[0];
            if (!task?.task_id || !task.objective) {
                await route.fulfill({ status: 422, contentType: 'application/json', body: JSON.stringify({ detail: 'task required' }) });
                return;
            }
            const resolvedJobId = payload.job_id || 'workforce-job-1';
            const body = {
                api_version: 'v1',
                tenant_id: currentTenantId,
                job: {
                    job_id: resolvedJobId,
                    tenant_id: currentTenantId,
                    workflow_name: 'agent_workforce',
                    status: 'running',
                    active_step: 'execute_workforce',
                    completed_steps: [],
                },
                result: {
                    run_id: resolvedJobId,
                    status: 'running',
                    success: false,
                    results: [],
                },
                metadata: {
                    subject_id: activeUser()?.id ?? 'user-test-example-com',
                    collection: payload.collection || 'general',
                    idempotency_key: payload.idempotency_key || null,
                    pending_result: {
                        task_id: task.task_id,
                        task_type: task.task_type || 'search',
                        agent_id: `${task.task_type || 'search'}-agent`,
                        output: `Completed ${task.objective}`,
                        tool_names: ['retrieve'],
                        metadata: {},
                        success: true,
                        error: null,
                    },
                },
                error: null,
            };
            workforceJobs.set(resolvedJobId, body);
            await route.fulfill({ status: 201, contentType: 'application/json', body: JSON.stringify(body) });
            return;
        }

        if (request.method() === 'GET' && jobId && !isResume) {
            const body = workforceJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Workforce job not found' }) });
                return;
            }
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
            return;
        }

        if (request.method() === 'POST' && jobId && isResume) {
            const body = workforceJobs.get(jobId);
            if (!body) {
                await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Workforce job not found' }) });
                return;
            }
            const metadata = body.metadata as Record<string, unknown>;
            const completed = {
                ...body,
                job: { ...(body.job as Record<string, unknown>), status: 'completed', active_step: null, completed_steps: ['execute_workforce'] },
                result: { run_id: jobId, status: 'completed', success: true, results: [metadata.pending_result] },
                metadata: { ...metadata, pending_result: undefined },
            };
            workforceJobs.set(jobId, completed);
            await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(completed) });
            return;
        }

        await route.fulfill({ status: 405, contentType: 'application/json', body: JSON.stringify({ detail: 'method not allowed' }) });
    });

}

export async function bootstrapTestUser(page: Page, email: string, password: string): Promise<void> {
    await stubCommonRoutes(page);
    ensureUser(email, password);
}

export async function loginAs(page: Page, email: string, password: string): Promise<void> {
    await stubCommonRoutes(page);
    activeUserEmail = null;
    await page.goto('/');
    await page.locator('input[name="email"]').fill(email);
    await page.locator('input[name="password"]').fill(password);
    await page.locator('button[type="submit"]').click();
}

export async function createTestTenant(page: Page, id: string, name: string): Promise<void> {
    const user = activeUser();
    if (!user) return;
    if (!user.tenants.some((tenant) => tenant.id === id)) {
        user.tenants.push({ id, display_name: name, role: 'owner' });
    }
    currentTenantId = id;
    await page.evaluate(() => undefined);
}
