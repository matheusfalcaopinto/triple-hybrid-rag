import { test, expect } from '@playwright/test';

import { loginAs, stubCommonRoutes } from './_fixtures';

test.describe('declared interface audit controls', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
    });

    test('chat surfaces agent-disabled gate and sends stable thread id', async ({ page }) => {
        let requestedUrl = '';
        await page.route(/\/v1\/chat\/stream(?:\?.*)?$/, async (route) => {
            requestedUrl = route.request().url();
            await route.fulfill({
                status: 200,
                contentType: 'text/event-stream',
                body: [
                    'event: metadata',
                    'data: {"event":"metadata","agent":"researcher","thread_id":"thread-visible","checkpoint_backend":"postgres"}',
                    '',
                    'event: error',
                    'data: {"event":"error","reason":"agent_disabled","error":"rag_agentic_rag_enabled is disabled"}',
                    '',
                    '',
                ].join('\n'),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Thread replay ID').fill('thread-visible');
        await page.getByRole('button', { name: 'Researcher' }).click();
        await page.getByPlaceholder('Ask the Researcher agent...').fill('continue this thread');
        await page.getByRole('button', { name: 'Send' }).click();

        await expect(page.getByText('Agent mode is disabled for this tenant')).toBeVisible();
        expect(new URL(requestedUrl).searchParams.get('thread_id')).toBe('thread-visible');
    });

    test('chat treats JSON event error frames as terminal and re-enables send', async ({ page }) => {
        await page.route(/\/v1\/chat\/stream(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'text/event-stream',
                body: [
                    'data: {"event":"metadata","thread_id":"json-event-thread","checkpoint_backend":"postgres"}',
                    '',
                    'data: {"event":"error","reason":"action_generation_failed","error":"RuntimeError: local model failed"}',
                    '',
                    '',
                ].join('\n'),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByRole('button', { name: 'Researcher' }).click();
        await page.getByPlaceholder('Ask the Researcher agent...').fill('trigger json event error');
        await page.getByRole('button', { name: 'Send' }).click();

        await expect(page.getByText('action_generation_failed: RuntimeError: local model failed')).toBeVisible();
        await expect(page.getByPlaceholder('Ask the Researcher agent...')).toBeEnabled();
        await page.getByPlaceholder('Ask the Researcher agent...').fill('second message after error');
        await expect(page.getByRole('button', { name: 'Send' })).toBeEnabled();
    });

    test('chat re-enables send after stream EOF without completion', async ({ page }) => {
        await page.route(/\/v1\/chat\/stream(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'text/event-stream',
                body: [
                    'event: token',
                    'data: {"token":"partial answer"}',
                    '',
                    '',
                ].join('\n'),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByPlaceholder('Ask the Default agent...').fill('trigger eof');
        await page.getByRole('button', { name: 'Send' }).click();

        await expect(page.getByText('partial answer')).toBeVisible();
        await expect(page.getByPlaceholder('Ask the Default agent...')).toBeEnabled();
        await page.getByPlaceholder('Ask the Default agent...').fill('second message after eof');
        await expect(page.getByRole('button', { name: 'Send' })).toBeEnabled();
    });

    test('memory page exposes provider, compression, store, search, and delete over /v1/memory', async ({ page }) => {
        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Memory', { exact: true }).click();

        await expect(page.locator('h2')).toContainText('Memory');
        await expect(page.getByLabel('Memory provider')).toContainText('postgres');
        await expect(page.getByText('Enabled')).toBeVisible();
        await expect(page.getByText('Existing tenant memory')).toBeVisible();

        await page.getByLabel('Public Memory ID').fill('mem-ui-contract');
        await page.getByLabel('Memory Text').fill('Memory created from the dashboard control');
        await page.getByLabel('Metadata JSON').fill('{"source":"e2e"}');
        await page.getByLabel('Compression JSON').fill('{"strategy":"summary"}');
        await page.getByRole('button', { name: 'Store Memory' }).click();

        await expect(page.getByText('Stored memory mem-ui-contract')).toBeVisible();
        await expect(page.getByText('Memory created from the dashboard control')).toBeVisible();

        await page.getByLabel('Search memory').fill('created from');
        await page.getByRole('button', { name: 'Search' }).click();
        await expect(page.getByText('Loaded 1 memory record(s)')).toBeVisible();

        const createdCard = page.locator('.config-item-card').filter({ hasText: 'mem-ui-contract' });
        await createdCard.getByRole('button', { name: 'Delete' }).click();
        await expect(page.getByText('Deleted memory mem-ui-contract')).toBeVisible();
    });

    test('graph page labels backend error DTO as unavailable instead of empty graph', async ({ page }) => {
        await page.route(/\/api\/graph\/data(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    nodes: [],
                    edges: [],
                    stats: { total_nodes: 0, total_edges: 0, entity_types: [] },
                    error: 'Database unavailable',
                }),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Graph Visualization', { exact: true }).click();

        await expect(page.getByText('Graph backend unavailable')).toBeVisible();
        await expect(page.getByText('Database unavailable')).toBeVisible();
        await expect(page.getByText('No entities match your filter criteria')).toHaveCount(0);
    });

    test('graph page labels HTTP 503 as unavailable when fetchApi throws', async ({ page }) => {
        await page.route(/\/api\/graph\/data(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 503,
                contentType: 'application/json',
                body: JSON.stringify({ detail: 'Database unavailable' }),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Graph Visualization', { exact: true }).click();

        await expect(page.getByText('Graph backend unavailable')).toBeVisible();
        await expect(page.getByText('Database unavailable')).toBeVisible();
        await expect(page.getByText('No entities match your filter criteria')).toHaveCount(0);
    });

    test('graph page runs authenticated v1 graph maintenance operations', async ({ page }) => {
        const seenOperations: string[] = [];
        await page.route(/\/api\/graph\/data(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    nodes: [],
                    edges: [],
                    stats: { total_nodes: 0, total_edges: 0, entity_types: [] },
                }),
            });
        });
        await page.route(/\/v1\/graphs\/(?:provider-status|provenance-url-health|temporal-decay|cascade-reevaluate|events(?:\/replay)?)(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            const tenantHeader = request.headers()['x-tenant-id'];
            expect(tenantHeader).toBeTruthy();
            expect(['default', 'tenant-a']).toContain(tenantHeader);

            if (url.pathname.endsWith('/provider-status')) {
                seenOperations.push('provider_status');
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        subject_id: 'user-test-example-com',
                        operation: 'provider_status',
                        status: 'ready',
                        provider: 'postgres',
                        health: { provider: 'postgres', ready: true, status: 'ready' },
                        external_services_used: false,
                    }),
                });
                return;
            }

            if (url.pathname.endsWith('/provenance-url-health')) {
                const payload = request.postDataJSON() as Record<string, unknown>;
                expect(payload.fetch_http).toBe(false);
                seenOperations.push('url_validation');
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        subject_id: 'user-test-example-com',
                        operation: 'url_validation',
                        status: 'pass',
                        checked_count: 1,
                        invalid_count: 0,
                        reachable: false,
                        results: [{ url: 'https://example.com/source', valid: true, reachable: false }],
                    }),
                });
                return;
            }

            if (url.pathname.endsWith('/temporal-decay')) {
                seenOperations.push('temporal_decay');
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        subject_id: 'user-test-example-com',
                        operation: 'temporal_decay',
                        status: 'pass',
                        decayed_confidence: 0.81,
                        decay_factor: 0.9,
                    }),
                });
                return;
            }

            if (url.pathname.endsWith('/cascade-reevaluate')) {
                seenOperations.push('cascade_reevaluate');
                await route.fulfill({
                    status: 201,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        subject_id: 'user-test-example-com',
                        operation: 'cascade_reevaluate',
                        status: 'pass',
                        persisted: true,
                        record_count: 1,
                        records: [{ fact_id: 'fact:demo', event_id: 'event:demo' }],
                    }),
                });
                return;
            }

            if (url.pathname.endsWith('/events/replay')) {
                seenOperations.push('event_replay');
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        subject_id: 'user-test-example-com',
                        operation: 'event_replay',
                        status: 'pass',
                        persisted: true,
                        projection_count: 1,
                        projections: [{ topic_id: 'topic:demo', fact_id: 'fact:demo' }],
                    }),
                });
                return;
            }

            seenOperations.push('event_append');
            const payload = request.postDataJSON() as Record<string, unknown>;
            expect(payload).not.toHaveProperty('actor');
            await route.fulfill({
                status: 201,
                contentType: 'application/json',
                body: JSON.stringify({
                    api_version: 'v1',
                    tenant_id: 'default',
                    subject_id: 'user-test-example-com',
                    operation: 'event_append',
                    status: 'pass',
                    persisted: true,
                    event: { topic_id: 'topic:demo', fact_id: 'fact:demo', actor: 'user-test-example-com' },
                }),
            });
        });

        await page.goto('/');
        await page.getByRole('button', { name: 'Graph Visualization' }).click();

        await expect(page.getByText('Graph Operations')).toBeVisible();
        await page.getByRole('button', { name: 'Check Provider Status' }).click();
        await expect(page.getByText('"operation": "provider_status"')).toBeVisible();
        await page.getByRole('button', { name: 'Validate Provenance URL' }).click();
        await expect(page.getByText('"operation": "url_validation"')).toBeVisible();
        await page.getByRole('button', { name: 'Apply Temporal Decay' }).click();
        await expect(page.getByText('"operation": "temporal_decay"')).toBeVisible();
        await page.getByRole('button', { name: 'Run Cascade Re-evaluation' }).click();
        await expect(page.getByText('"operation": "cascade_reevaluate"')).toBeVisible();
        await page.getByRole('button', { name: 'Append Graph Event' }).click();
        await expect(page.getByText('"operation": "event_append"')).toBeVisible();
        await page.getByRole('button', { name: 'Replay Graph Events' }).click();
        await expect(page.getByText('"operation": "event_replay"')).toBeVisible();
        expect(seenOperations).toEqual([
            'provider_status',
            'url_validation',
            'temporal_decay',
            'cascade_reevaluate',
            'event_append',
            'event_replay',
        ]);
    });

    test('chat workforce panel submits and resumes durable workforce jobs', async ({ page }) => {
        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();

        await expect(page.getByText('Agent Workforce')).toBeVisible();
        await page.getByLabel('Task Type').selectOption('document');
        await page.getByLabel('Task ID').fill('doc-task-1');
        await page.locator('#workforce-objective').fill('Summarize the uploaded evidence');
        await page.getByLabel('Content').fill('Evidence payload');
        await page.getByLabel('Job ID', { exact: true }).fill('workforce-ui-job');
        await page.getByLabel('Idempotency Key', { exact: true }).fill('workforce-ui-key');
        await page.getByRole('button', { name: 'Submit Workforce Task' }).click();

        await expect(page.getByText('Workforce job workforce-ui-job running')).toBeVisible();
        await expect(page.getByLabel('Workforce result count')).toContainText('0 result(s)');

        await page.getByRole('button', { name: 'Check Job Status' }).click();
        await expect(page.getByText('Workforce job workforce-ui-job running')).toBeVisible();
        await expect(page.getByLabel('Workforce result count')).toContainText('0 result(s)');

        await page.getByRole('button', { name: 'Resume Job' }).click();
        await expect(page.getByText('Workforce job workforce-ui-job completed')).toBeVisible();
        await expect(page.getByLabel('Workforce result count')).toContainText('1 result(s)');
        await expect(page.getByText('Completed Summarize the uploaded evidence')).toBeVisible();

        await page.getByRole('button', { name: 'Load Available Tools' }).click();
        await expect(page.getByText('hybrid_search')).toBeVisible();
        await expect(page.getByText('available', { exact: true })).toBeVisible();
        await expect(page.getByText('code_review')).toBeVisible();
        await expect(page.getByText('dependency unavailable: code indexer is not configured')).toBeVisible();
    });
    test('chat workforce panel surfaces backend 503 detail instead of generic fetch failure', async ({ page }) => {
        await page.route(/\/v1\/agents\/workforce(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 503,
                contentType: 'application/json',
                body: JSON.stringify({
                    detail: {
                        reason: 'workforce_execution_failed',
                        error: 'workforce failed after receiving request',
                    },
                }),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Task ID').fill('doc-task-503');
        await page.locator('#workforce-objective').fill('Trigger backend 503');
        await page.getByRole('button', { name: 'Submit Workforce Task' }).click();

        await expect(page.getByText('workforce_execution_failed: workforce failed after receiving request')).toBeVisible();
        await expect(page.getByRole('button', { name: 'Submit Workforce Task' })).toBeEnabled();
    });

    test('chat workforce panel recovers explicit job status after submit transport failure', async ({ page }) => {
        const recoveredJobId = 'workforce-recovered-job';
        await page.route(/\/v1\/agents\/workforce(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            if (request.method() === 'POST' && url.pathname === '/v1/agents/workforce') {
                await route.abort('failed');
                return;
            }
            if (request.method() === 'GET' && url.pathname === `/v1/agents/workforce/${recoveredJobId}`) {
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        job: {
                            job_id: recoveredJobId,
                            tenant_id: 'default',
                            workflow_name: 'agent_workforce',
                            status: 'completed',
                            active_step: null,
                            completed_steps: ['execute_workforce'],
                        },
                        result: {
                            run_id: recoveredJobId,
                            status: 'completed',
                            success: true,
                            results: [
                                {
                                    task_id: 'recover-task',
                                    task_type: 'search',
                                    agent_id: 'search-agent',
                                    output: 'Recovered persisted workforce result',
                                    tool_names: ['retrieve'],
                                    metadata: {},
                                    success: true,
                                    error: null,
                                },
                            ],
                        },
                        metadata: { subject_id: 'user-test-example-com', collection: 'general', idempotency_key: null },
                        error: null,
                    }),
                });
                return;
            }
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Task ID').fill('recover-task');
        await page.locator('#workforce-objective').fill('Recover submitted job');
        await page.getByLabel('Job ID', { exact: true }).fill(recoveredJobId);
        await page.getByRole('button', { name: 'Submit Workforce Task' }).click();

        await expect(page.getByText(`Recovered workforce job ${recoveredJobId} completed after submit response was unavailable.`)).toBeVisible();
        await expect(page.getByText('Failed to fetch')).toHaveCount(0);
        await expect(page.getByLabel('Workforce result count')).toContainText('1 result(s)');
        await expect(page.getByText('Recovered persisted workforce result')).toBeVisible();
    });

    test('chat adversarial panel exposes four-phase failure, status, counterarguments, and resume', async ({ page }) => {
        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();

        await expect(page.getByText('Adversarial Synthesis')).toBeVisible();
        await page.getByLabel('Adversarial Query').fill('Challenge this answer with tenant evidence');
        await page.getByLabel('Adversarial Job ID').fill('adversarial-ui-job');
        await page.getByLabel('Adversarial Idempotency Key').fill('adversarial-ui-key');
        await page.getByRole('button', { name: 'Run Adversarial Flow' }).click();

        await expect(page.getByText('Adversarial job adversarial-ui-job failed')).toBeVisible();
        await expect(page.getByText('Four Phase Trace')).toBeVisible();
        await expect(page.getByText('Present', { exact: true })).toBeVisible();
        await expect(page.getByText('Challenge', { exact: true })).toBeVisible();
        await expect(page.getByText('Bridge', { exact: true })).toBeVisible();
        await expect(page.getByText('Counterarguments')).toBeVisible();
        await expect(page.getByText('A plausible counterargument from tenant evidence')).toBeVisible();

        await page.getByRole('button', { name: 'Check Adversarial Status' }).click();
        await expect(page.getByText('Adversarial job adversarial-ui-job failed')).toBeVisible();

        await page.getByRole('button', { name: 'Resume Adversarial Job' }).click();
        await expect(page.getByText('Adversarial job adversarial-ui-job completed')).toBeVisible();
        await expect(page.getByText('Synthesize', { exact: true })).toBeVisible();
        await expect(page.getByText('Final synthesis after resume').first()).toBeVisible();
    });

    test('chat adversarial panel recovers explicit job status after submit transport failure', async ({ page }) => {
        const recoveredJobId = 'adversarial-recovered-job';
        await page.route(/\/v1\/agents\/adversarial(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            if (request.method() === 'POST' && url.pathname === '/v1/agents/adversarial') {
                await route.abort('failed');
                return;
            }
            if (request.method() === 'GET' && url.pathname === `/v1/agents/adversarial/${recoveredJobId}`) {
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        job: {
                            job_id: recoveredJobId,
                            tenant_id: 'default',
                            workflow_name: 'adversarial_synthesis',
                            status: 'completed',
                            active_step: null,
                            completed_steps: ['present', 'challenge', 'bridge', 'synthesize'],
                        },
                        result: {
                            query: 'Recover adversarial job',
                            answer: 'Recovered adversarial synthesis',
                            steps: [
                                { phase: 'present', content: 'Recovered present phase', success: true, metadata: {} },
                                { phase: 'challenge', content: 'Recovered challenge phase', success: true, metadata: {} },
                                { phase: 'bridge', content: 'Recovered bridge phase', success: true, metadata: {} },
                                { phase: 'synthesize', content: 'Recovered adversarial synthesis', success: true, metadata: {} },
                            ],
                            claims: [],
                            evidence: [],
                            counterarguments: [{ argument: 'Recovered counterargument' }],
                            uncertainty: [],
                            metadata: { protocol: 'present_challenge_bridge_synthesize', verified: false, phase_count: 4 },
                        },
                        metadata: { subject_id: 'user-test-example-com', collection: 'general', idempotency_key: null, checkpoint_count: 4 },
                        error: null,
                    }),
                });
                return;
            }
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Adversarial Query').fill('Recover adversarial job');
        await page.getByLabel('Adversarial Job ID').fill(recoveredJobId);
        await page.getByRole('button', { name: 'Run Adversarial Flow' }).click();

        await expect(page.getByText(`Recovered adversarial job ${recoveredJobId} completed after submit response was unavailable.`)).toBeVisible();
        await expect(page.getByText('Failed to fetch')).toHaveCount(0);
        await expect(page.getByText('Four Phase Trace')).toBeVisible();
        await expect(page.getByText('Recovered adversarial synthesis').first()).toBeVisible();
        await expect(page.getByText('Recovered counterargument')).toBeVisible();
    });


    test('chat autonomous loop submits generated ids, displays iterations, resumes, and stops', async ({ page }) => {
        let submittedPayload: Record<string, unknown> | null = null;
        let submittedTenant: string | undefined;
        await page.route(/\/v1\/agents\/loop(?:\?.*)?$/, async (route) => {
            if (route.request().method() !== 'POST') {
                await route.fallback();
                return;
            }
            submittedTenant = route.request().headers()['x-tenant-id'];
            submittedPayload = route.request().postDataJSON() as Record<string, unknown>;
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await expect(page.getByText('Autonomous Loop')).toBeVisible();
        await page.getByLabel('Loop Objectives').fill(`Find stale claims\nDraft next retrieval action`);
        await page.getByLabel('Loop Collection').fill('loop-corpus');
        await page.getByLabel('Loop Max Iterations').fill('2');
        await page.getByRole('button', { name: 'Submit Loop' }).click();

        await expect(page.getByText(/Loop job loop-ui-.* running/)).toBeVisible();
        await expect(page.locator('span[aria-label="Loop job id"]')).toContainText(/^loop-ui-/);
        await expect(page.getByLabel('Loop iterations')).toContainText('1/2 iteration(s)');
        await expect(page.getByText('Processed Find stale claims')).toBeVisible();
        expect(submittedTenant).toBe('default');
        expect(submittedPayload?.job_id).toMatch(/^loop-ui-/);
        expect(submittedPayload).toMatchObject({
            collection: 'loop-corpus',
            max_iterations: 2,
            objectives: ['Find stale claims', 'Draft next retrieval action'],
            metadata: { surface: 'dashboard_chat_loop' },
        });

        await page.getByRole('button', { name: 'Resume Loop' }).click();
        await expect(page.getByText(/Loop job loop-ui-.* completed/)).toBeVisible();
        await expect(page.getByLabel('Loop checkpoint count')).toContainText('2 checkpoint(s)');
        await expect(page.getByText('Loop completed after resume')).toBeVisible();

        await page.getByRole('button', { name: 'Stop Loop' }).click();
        await expect(page.getByText(/Loop job loop-ui-.* cancelled/)).toBeVisible();
    });

    test('chat autonomous loop recovers explicit job status after submit transport failure', async ({ page }) => {
        const recoveredJobId = 'loop-recovered-job';
        await page.route(/\/v1\/agents\/loop(?:\/[^/?]+)?(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            if (request.method() === 'POST' && url.pathname === '/v1/agents/loop') {
                await route.abort('failed');
                return;
            }
            if (request.method() === 'GET' && url.pathname === `/v1/agents/loop/${recoveredJobId}`) {
                await route.fulfill({
                    status: 200,
                    contentType: 'application/json',
                    body: JSON.stringify({
                        api_version: 'v1',
                        tenant_id: 'default',
                        job: {
                            job_id: recoveredJobId,
                            tenant_id: 'default',
                            workflow_name: 'autonomous_orchestration_loop',
                            status: 'completed',
                            active_step: null,
                            completed_steps: ['loop_iteration_1'],
                        },
                        result: {
                            success: true,
                            results: [{ summary: 'Recovered autonomous loop result', iteration: 1 }],
                            queue: [{ objective: 'Recover loop job', position: 0 }],
                            status: { budget_remaining: 0, max_iterations: 1 },
                        },
                        metadata: { subject_id: 'user-test-example-com', collection: 'general', idempotency_key: null, checkpoint_count: 1, max_iterations: 1 },
                        error: null,
                    }),
                });
                return;
            }
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Loop Objectives').fill('Recover loop job');
        await page.getByLabel('Loop Job ID').fill(recoveredJobId);
        await page.getByRole('button', { name: 'Submit Loop' }).click();

        await expect(page.getByText(`Recovered loop job ${recoveredJobId} completed`)).toBeVisible();
        await expect(page.getByText('Failed to fetch')).toHaveCount(0);
        await expect(page.getByText('Recovered autonomous loop result')).toBeVisible();
    });

    test('chat autonomous loop surfaces disabled flag and forbidden tenant errors', async ({ page }) => {
        await page.route(/\/v1\/agents\/loop(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 403,
                contentType: 'application/json',
                body: JSON.stringify({ detail: 'Orchestration API requires rag_loop_enabled' }),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Loop Objectives').fill('Trigger disabled loop flag');
        await page.getByRole('button', { name: 'Submit Loop' }).click();

        await expect(page.getByText('Orchestration API requires rag_loop_enabled')).toBeVisible();
        await expect(page.getByRole('button', { name: 'Submit Loop' })).toBeEnabled();
    });

    test('chat autonomous loop surfaces execution failures without stale recovery', async ({ page }) => {
        await page.route(/\/v1\/agents\/loop(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 503,
                contentType: 'application/json',
                body: JSON.stringify({
                    detail: {
                        reason: 'orchestration_execution_failed',
                        error: 'loop budget exhausted before completion',
                    },
                }),
            });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Loop Objectives').fill('Trigger loop execution failure');
        await page.getByRole('button', { name: 'Submit Loop' }).click();

        await expect(page.getByText('orchestration_execution_failed: loop budget exhausted before completion')).toBeVisible();
        await expect(page.locator('span[aria-label="Loop job id"]')).toHaveCount(0);
    });

    test('chat autonomous loop requests human review and exposes review payload evidence and hashes', async ({ page }) => {
        let submittedPayload: Record<string, unknown> | null = null;
        let listedJobId: string | null = null;
        let detailRequested = false;
        let decisionPayload: Record<string, unknown> | null = null;

        await page.route(/\/v1\/agents\/loop(?:\?.*)?$/, async (route) => {
            if (route.request().method() === 'POST') {
                submittedPayload = route.request().postDataJSON() as Record<string, unknown>;
            }
            await route.fallback();
        });

        await page.route(/\/v1\/agents\/human-reviews(?:\/[^/?]+)?(?:\/decision)?(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            const parts = url.pathname.split('/').filter(Boolean);
            const reviewId = parts[3] ? decodeURIComponent(parts[3]) : 'review-loop-1';
            const isDecision = parts[4] === 'decision';
            const review = {
                review_id: reviewId,
                tenant_id: 'default',
                subject_id: 'user-test-example-com',
                job_id: url.searchParams.get('job_id') || 'loop-human-review',
                workflow_name: 'autonomous_orchestration_loop',
                step: 'apply_loop_effect',
                action: { effect: 'persist_candidate_relation', relation_id: 'rel-review-1' },
                evidence: { citation_id: 'cite-review-1', confidence: 0.82 },
                config: { model_profile: 'local-test', policy: 'human_gate' },
                action_hash: 'acthash123',
                evidence_hash: 'evhash456',
                config_hash: 'cfghash789',
                proposal_hash: 'proposalhash000',
                status: 'pending',
                created_at: '2026-09-08T00:00:00Z',
                updated_at: '2026-09-08T00:00:00Z',
                metadata: { require_human_review: true },
            };

            if (request.method() === 'GET' && parts.length === 3) {
                listedJobId = url.searchParams.get('job_id');
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ reviews: [review] }) });
                return;
            }
            if (request.method() === 'GET' && parts.length === 4) {
                detailRequested = true;
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...review, action: { ...review.action, detail_loaded: true } }) });
                return;
            }
            if (request.method() === 'POST' && isDecision) {
                decisionPayload = request.postDataJSON() as Record<string, unknown>;
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...review, status: 'approved', decision: 'approved', reason: decisionPayload.reason }) });
                return;
            }
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Loop Objectives').fill('Persist reviewed loop effect');
        await page.getByLabel('Loop Job ID').fill('loop-human-review');
        await page.getByLabel('Loop Collection').fill('review-corpus');
        await page.getByLabel('Require human review before applying loop effects').check();
        await page.getByRole('button', { name: 'Submit Loop' }).click();

        expect(submittedPayload).toMatchObject({
            job_id: 'loop-human-review',
            collection: 'review-corpus',
            metadata: { surface: 'dashboard_chat_loop', require_human_review: true },
        });

        await page.getByRole('button', { name: 'Load Human Reviews' }).click();
        await expect(page.getByText('Loaded 1 pending human review(s).')).toBeVisible();
        expect(listedJobId).toBe('loop-human-review');
        await expect(page.getByLabel('Human review config hash')).toContainText('cfghash789');
        await expect(page.getByText('persist_candidate_relation')).toBeVisible();
        await expect(page.getByText('cite-review-1')).toBeVisible();
        await expect(page.getByText('human_gate')).toBeVisible();

        await page.getByRole('button', { name: 'Refresh Review Detail' }).click();
        await expect(page.getByText('detail_loaded')).toBeVisible();
        expect(detailRequested).toBe(true);

        await page.getByLabel('Human Review Decision Reason').fill('Evidence and config hash match the intended operation.');
        await page.getByRole('button', { name: 'Approve Review' }).click();
        await expect(page.getByText('Human review review-loop-1 approved (ready to apply).')).toBeVisible();
        expect(decisionPayload).toMatchObject({
            decision: 'approved',
            reason: 'Evidence and config hash match the intended operation.',
            expected_status: 'pending',
            idempotency_key: 'human-review-ui-review-loop-1-approved',
        });
        expect(decisionPayload).not.toHaveProperty('tenant_id');
        expect(decisionPayload).not.toHaveProperty('subject_id');
        expect(decisionPayload).not.toHaveProperty('roles');
    });

    test('human review decisions surface forbidden and conflict responses', async ({ page }) => {
        let attempt = 0;
        await page.route(/\/v1\/agents\/human-reviews(?:\/[^/?]+)?(?:\/decision)?(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            const parts = url.pathname.split('/').filter(Boolean);
            const review = {
                review_id: 'review-conflict-1',
                tenant_id: 'default',
                subject_id: 'user-test-example-com',
                job_id: 'loop-conflict-review',
                workflow_name: 'autonomous_orchestration_loop',
                step: 'apply_loop_effect',
                action: { effect: 'write_graph_event' },
                evidence: { citation_id: 'cite-conflict' },
                config: { policy: 'human_gate' },
                action_hash: 'acthash-conflict',
                evidence_hash: 'evhash-conflict',
                config_hash: 'cfghash-conflict',
                proposal_hash: 'proposalhash-conflict',
                status: 'pending',
                created_at: '2026-09-08T00:00:00Z',
                updated_at: '2026-09-08T00:00:00Z',
                metadata: {},
            };
            if (request.method() === 'GET' && parts.length === 3) {
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ reviews: [review] }) });
                return;
            }
            if (request.method() === 'POST' && parts[4] === 'decision') {
                attempt += 1;
                if (attempt === 1) {
                    await route.fulfill({ status: 403, contentType: 'application/json', body: JSON.stringify({ detail: 'human review decision requires reviewer role' }) });
                    return;
                }
                await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'human review status is approved; expected pending' }) });
                return;
            }
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Loop Job ID').fill('loop-conflict-review');
        await page.getByRole('button', { name: 'Load Human Reviews' }).click();
        await expect(page.getByText('write_graph_event')).toBeVisible();

        await page.getByLabel('Human Review Decision Reason').fill('First forbidden attempt.');
        await page.getByRole('button', { name: 'Reject Review' }).click();
        await expect(page.getByText('human review decision requires reviewer role')).toBeVisible();
        await expect(page.getByRole('button', { name: 'Reject Review' })).toBeEnabled();

        await page.getByRole('button', { name: 'Reject Review' }).click();
        await expect(page.getByText('human review status is approved; expected pending')).toBeVisible();
        await expect(page.getByRole('button', { name: 'Reject Review' })).toBeEnabled();
    });

    test('agent budget UI auto-loads current session and manual reset sends reason only', async ({ page }) => {
        let resetPayload: Record<string, unknown> | null = null;
        let currentRequests = 0;
        let requestedTenant: string | undefined;
        await page.route(/\/v1\/agents\/budget\/current(?:\?.*)?$/, async (route) => {
            currentRequests += 1;
            requestedTenant = route.request().headers()['x-tenant-id'];
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    session_id: 'budget-current-ui-1',
                    tenant_id: 'default',
                    subject_id: 'user-test-example-com',
                    enabled: true,
                    max_tokens_per_session: 1000,
                    max_cost_per_session: 2.5,
                    used_tokens: 240,
                    reserved_tokens: 40,
                    used_cost: 0.75,
                    reserved_cost: 0.1,
                    remaining_tokens: 720,
                    remaining_cost: 1.65,
                    reservations: [{ reservation_id: 'reservation-ui-1', tokens: 40 }],
                }),
            });
        });
        await page.route(/\/v1\/agents\/budget\/sessions\/[^/?]+(?:\/reset)?(?:\?.*)?$/, async (route) => {
            const request = route.request();
            const url = new URL(request.url());
            const sessionId = decodeURIComponent(url.pathname.split('/').filter(Boolean)[4]);
            const body = {
                session_id: sessionId,
                tenant_id: 'default',
                subject_id: 'user-test-example-com',
                enabled: true,
                max_tokens_per_session: 1000,
                max_cost_per_session: 2.5,
                used_tokens: request.method() === 'POST' ? 0 : 240,
                reserved_tokens: 40,
                used_cost: request.method() === 'POST' ? 0 : 0.75,
                reserved_cost: 0.1,
                remaining_tokens: request.method() === 'POST' ? 1000 : 720,
                remaining_cost: request.method() === 'POST' ? 2.5 : 1.65,
                reservations: [{ reservation_id: 'reservation-ui-1', tokens: 40 }],
            };
            if (request.method() === 'GET') {
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
                return;
            }
            if (request.method() === 'POST' && url.pathname.endsWith('/reset')) {
                resetPayload = request.postDataJSON() as Record<string, unknown>;
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
                return;
            }
            await route.fallback();
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();

        await expect(page.getByText('Loaded current budget session budget-current-ui-1.')).toBeVisible();
        await expect(page.getByLabel('Budget session id')).toContainText('budget-current-ui-1');
        await expect(page.getByLabel('Budget remaining tokens')).toContainText('720');
        await expect(page.getByLabel('Budget reservations')).toContainText('1 reservation(s)');
        expect(requestedTenant).toBe('default');

        await page.getByRole('button', { name: 'Reload Current Budget' }).click();
        expect(currentRequests).toBeGreaterThanOrEqual(2);

        await page.getByRole('button', { name: 'Show Manual Budget Session' }).click();
        await page.getByLabel('Manual Budget Session ID').fill('budget-session-ui-1');
        await page.getByRole('button', { name: 'Load Manual Budget Status' }).click();
        await expect(page.getByText('Loaded budget session budget-session-ui-1.')).toBeVisible();

        await page.getByLabel('Budget Reset Reason').fill('Review approved rerun reset.');
        await page.getByRole('button', { name: 'Reset Budget Session' }).click();
        await expect(page.getByText('Reset budget session budget-session-ui-1.')).toBeVisible();
        await expect(page.getByLabel('Budget remaining tokens')).toContainText('1000');
        expect(resetPayload).toEqual({ reason: 'Review approved rerun reset.' });
        expect(resetPayload).not.toHaveProperty('tenant_id');
        expect(resetPayload).not.toHaveProperty('subject_id');
        expect(resetPayload).not.toHaveProperty('roles');
    });

    test('agent budget current 404 displays disabled state and manual reset surfaces authorization errors', async ({ page }) => {
        await page.route(/\/v1\/agents\/budget\/current(?:\?.*)?$/, async (route) => {
            await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Current budget session has not been resolved for this request' }) });
        });
        await page.route(/\/v1\/agents\/budget\/sessions\/[^/?]+\/reset(?:\?.*)?$/, async (route) => {
            await route.fulfill({ status: 403, contentType: 'application/json', body: JSON.stringify({ detail: { code: 'budget_forbidden', message: 'budget reset requires admin or owner' } }) });
        });

        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await expect(page.getByText('No active budget session resolved for this request. Budget controls are disabled until the server binds a session.')).toBeVisible();

        await page.getByRole('button', { name: 'Show Manual Budget Session' }).click();
        await page.getByLabel('Manual Budget Session ID').fill('budget-forbidden-ui');
        await page.getByRole('button', { name: 'Reset Budget Session' }).click();

        await expect(page.getByText('budget reset requires admin or owner')).toBeVisible();
        await expect(page.getByRole('button', { name: 'Reset Budget Session' })).toBeEnabled();
    });

    test('chat autonomous loop clears stale response when tenant changes', async ({ page }) => {
        await loginAs(page, 'test@example.com', 'test-password-123');
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await page.getByLabel('Loop Objectives').fill('Tenant-scoped loop result');
        await page.getByLabel('Loop Job ID').fill('loop-tenant-clear');
        await page.getByRole('button', { name: 'Submit Loop' }).click();
        await expect(page.locator('span[aria-label="Loop job id"]')).toContainText('loop-tenant-clear');

        const currentTenant = await page.locator('.tenant-selector-dropdown').inputValue();
        const options = await page.locator('.tenant-selector-dropdown option').evaluateAll((items, selected) =>
            items
                .map((item) => (item as HTMLOptionElement).value)
                .filter((value) => value && value !== selected),
            currentTenant,
        );
        expect(options.length).toBeGreaterThan(0);
        await page.locator('.tenant-selector-dropdown').selectOption(options[0]);
        await expect(page.locator('span[aria-label="Loop job id"]')).toHaveCount(0);
        await expect(page.getByText('Loop job loop-tenant-clear running')).toHaveCount(0);
    });
});
