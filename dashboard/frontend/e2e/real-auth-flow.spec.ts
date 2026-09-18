import {
    expect,
    test,
    type Page,
    type Request,
    type Response as PlaywrightResponse,
} from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

interface RealFlowCredentials {
    email: string;
    password: string;
    tenant_a: string;
    tenant_b: string;
}

interface CanonicalSnapshot {
    tenant_id: string;
    document_count: number;
    receipt_count: number;
    child_chunk_count: number;
    occurrence_count: number;
    evidence_link_count: number;
    fact_chunk_count: number;
    receipt_statuses: string[];
}

interface QueryContract {
    status: number;
    total_results: number;
    answer_status: string | null;
    generation_status: string | null;
    verification_status: string | null;
    provider_model: string | null;
    evidence_count: number;
    answer_has_text: boolean;
    result_has_fact: boolean;
}

interface HistoryEntry {
    query?: string;
    results_count?: number;
}

const enabled = process.env.THR_REAL_AUTH_FLOW_E2E === '1';
const credentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const adminDsn = process.env.THR_REAL_FLOW_ADMIN_DSN;
const frontendUrl = process.env.THR_REAL_FLOW_FRONTEND_URL ?? 'https://localhost:5173';
const backendUrl = process.env.THR_REAL_FLOW_BACKEND_URL ?? 'http://127.0.0.1:8019';
const artifactDir = process.env.THR_REAL_FLOW_ARTIFACT_DIR ?? mkdtempSync(path.join(tmpdir(), 'thr-real-flow-'));
const specDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(specDir, '../../..');

test.skip(
    !enabled,
    'Set THR_REAL_AUTH_FLOW_E2E=1 with THR_REAL_FLOW_CREDENTIALS_FILE and THR_REAL_FLOW_ADMIN_DSN to run the real backend/browser acceptance flow.',
);


async function waitForResponseOrRequestFailure(
    page: Page,
    predicate: (url: string) => boolean,
    action: () => Promise<void>,
    timeoutMs = 60_000,
): Promise<PlaywrightResponse> {
    return new Promise<PlaywrightResponse>((resolve, reject) => {
        let settled = false;
        const cleanup = () => {
            page.off('response', onResponse);
            page.off('requestfailed', onRequestFailed);
            clearTimeout(timeout);
        };
        const finish = (callback: () => void) => {
            if (settled) return;
            settled = true;
            cleanup();
            callback();
        };
        const onResponse = (response: PlaywrightResponse) => {
            if (!predicate(response.url())) return;
            finish(() => resolve(response));
        };
        const onRequestFailed = (request: Request) => {
            if (!predicate(request.url())) return;
            const path = new URL(request.url()).pathname;
            finish(() =>
                reject(
                    new Error(
                        `Request failed before response: ${path} ${request.failure()?.errorText ?? 'unknown failure'}`,
                    ),
                ),
            );
        };
        const timeout = setTimeout(() => {
            finish(() => reject(new Error('Timed out waiting for matching response')));
        }, timeoutMs);
        page.on('response', onResponse);
        page.on('requestfailed', onRequestFailed);
        void action().catch((error: unknown) => {
            finish(() => reject(error));
        });
    });
}

test.describe('real authenticated RAG flow', () => {
    test('uploads, retrieves evidence, persists history, and cancels stale tenant streams', async ({ page }) => {
        test.setTimeout(300_000);
        expect(credentialsPath, 'THR_REAL_FLOW_CREDENTIALS_FILE is required').toBeTruthy();
        expect(adminDsn, 'THR_REAL_FLOW_ADMIN_DSN is required').toBeTruthy();

        const credentials = JSON.parse(readFileSync(credentialsPath as string, 'utf8')) as RealFlowCredentials;
        const runId = Date.now().toString(36);
        const factToken = `beacon-${runId}`;
        const factText = `Synthetic RAG evidence ${factToken}: The answer beacon is cerulean velociraptor.`;
        const queryText = `For ${factToken}, answer with the exact sentence "The answer beacon is cerulean velociraptor" and cite the supplied evidence label.`;
        const uploadPath = path.join(artifactDir, `real-flow-${runId}.txt`);
        const events: Array<Record<string, unknown>> = [];

        mkdirSync(artifactDir, { recursive: true });
        writeFileSync(uploadPath, `${factText}\n`, 'utf8');

        const log = (step: string, data: Record<string, unknown> = {}) => {
            events.push({ step, ...data });
            writeFileSync(path.join(artifactDir, 'real-auth-flow-events.json'), JSON.stringify(events, null, 2), 'utf8');
        };

        page.on('requestfailed', (request) => {
            log('request_failed', {
                url: request.url().replace(/([?&](?:password|token|key|session)[^=]*=)[^&]+/gi, '$1[redacted]'),
                failure: request.failure()?.errorText,
            });
        });

        log('run_start', { factToken, tenant: credentials.tenant_a });

        const before = readCanonicalSnapshot(credentials.tenant_a, factToken);

        await page.goto(frontendUrl, { waitUntil: 'domcontentloaded' });
        await expect(page.getByLabel('Email')).toBeVisible({ timeout: 10_000 });
        await page.getByLabel('Email').fill(credentials.email);
        await page.getByLabel('Password').fill(credentials.password);
        const loginResponsePromise = page.waitForResponse((response) => response.url().includes('/api/auth/login'));
        await page.getByRole('button', { name: /sign in/i }).click();
        const loginResponse = await loginResponsePromise;
        log('login_response', { status: loginResponse.status() });
        expect(loginResponse.ok()).toBe(true);

        await expect(page.locator('.tenant-selector-dropdown')).toBeVisible({ timeout: 15_000 });
        await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_a);
        await expect(page.locator('.tenant-selector-dropdown')).toHaveValue(credentials.tenant_a, { timeout: 10_000 });
        log('tenant_selected', { tenant: credentials.tenant_a });

        await page.locator('.nav-item').filter({ hasText: 'File Ingestion' }).click();
        await expect(page.getByText('Drop files here or click to browse')).toBeVisible({ timeout: 10_000 });
        const uploadResponsePromise = page.waitForResponse((response) => response.url().includes('/api/ingest/upload'));
        await page.locator('.upload-zone input[type=file]').setInputFiles(uploadPath);
        const uploadResponse = await uploadResponsePromise;
        const uploadBody = await uploadResponse.json().catch(() => ({})) as { job_id?: string; file_type?: string };
        log('upload_response', {
            status: uploadResponse.status(),
            job_id_present: Boolean(uploadBody.job_id),
            file_type: uploadBody.file_type,
        });
        expect(uploadResponse.ok()).toBe(true);
        expect(uploadBody.job_id).toBeTruthy();

        const job = await waitForIngestionJob(page, uploadBody.job_id as string, credentials.tenant_a);
        log('ingestion_status', {
            statusCode: job.statusCode,
            status: job.body.status,
            progress: job.body.progress,
            child_chunks: job.body.result?.child_chunks,
            error_present: Boolean(job.body.error),
        });
        expect(job.body.status, JSON.stringify(job).slice(0, 1_000)).toBe('completed');

        const after = readCanonicalSnapshot(credentials.tenant_a, factToken);
        log('canonical_pg_snapshot', after as unknown as Record<string, unknown>);
        expect(after.receipt_count).toBeGreaterThan(before.receipt_count);
        expect(after.child_chunk_count).toBeGreaterThan(before.child_chunk_count);
        expect(after.occurrence_count).toBeGreaterThan(before.occurrence_count);
        expect(after.fact_chunk_count).toBeGreaterThan(0);
        expect(after.receipt_statuses.some((status) => ['completed', 'indexed'].includes(status))).toBe(true);

        await page.locator('.nav-item').filter({ hasText: 'RAG Studio' }).click();
        await expect(page.getByRole('heading', { name: 'RAG Studio' })).toBeVisible({ timeout: 10_000 });
        await page.locator('input[placeholder="Enter your query..."]').fill(queryText);
        const streamResponse = await waitForResponseOrRequestFailure(
            page,
            (url) => url.includes('/v1/query/stream'),
            async () => {
                await page.getByRole('button', { name: /Search/i }).click();
            },
        );
        log('rag_stream_response', { status: streamResponse.status() });
        expect(streamResponse.ok()).toBe(true);
        await expect(page.getByText('Streaming answer complete.').first()).toBeVisible({ timeout: 60_000 });
        await expect(page.getByRole('button', { name: /Search/i })).toBeEnabled({ timeout: 60_000 });

        const directQuery = await queryContract(page, queryText, credentials.tenant_a, factToken);
        log('direct_query_contract', directQuery as unknown as Record<string, unknown>);
        expect(directQuery.status).toBe(200);
        expect(directQuery.answer_has_text).toBe(true);
        expect(directQuery.generation_status).toBe('succeeded');
        expect(directQuery.total_results).toBeGreaterThan(0);
        expect(directQuery.evidence_count).toBeGreaterThan(0);
        expect(directQuery.result_has_fact).toBe(true);
        expect(directQuery.verification_status).toBe('verified');

        const absentToken = `absent-${Date.now().toString(36)}-not-in-corpus`;
        const noEvidenceQuery = await queryContract(page, absentToken, credentials.tenant_b, factToken, 5);
        log('no_evidence_query_contract', noEvidenceQuery as unknown as Record<string, unknown>);
        expect(noEvidenceQuery.total_results).toBe(0);
        expect(noEvidenceQuery.evidence_count).toBe(0);
        expect(noEvidenceQuery.verification_status).not.toBe('verified');

        await page.locator('.nav-item').filter({ hasText: 'History' }).click();
        await expect(page.getByRole('heading', { name: 'Query History' })).toBeVisible({ timeout: 10_000 });
        await expect(page.getByText(queryText).first()).toBeVisible({ timeout: 15_000 });
        const history = await page.evaluate(async ({ tenant }) => {
            const response = await fetch('/v1/history', { credentials: 'include', headers: { 'X-Tenant-ID': tenant } });
            const body = await response.json().catch(() => ({}));
            const entries = Array.isArray(body.entries) ? body.entries : [];
            return {
                status: response.status,
                total: body.total,
                entries: entries.slice(0, 5).map((entry: HistoryEntry) => ({
                    query: entry.query,
                    results_count: entry.results_count,
                })),
            };
        }, { tenant: credentials.tenant_a });
        const historyQueryPresent = history.entries.some((entry: HistoryEntry) => entry.query === queryText);
        log('history_contract', { status: history.status, total: history.total, query_present: historyQueryPresent });
        expect(history.status).toBe(200);
        expect(historyQueryPresent).toBe(true);

        await page.locator('.nav-item').filter({ hasText: 'RAG Studio' }).click();
        await page.locator('input[placeholder="Enter your query..."]').fill(`${queryText} Provide a detailed answer slowly.`);
        await page.getByRole('button', { name: /Search/i }).click();
        await expect(page.getByRole('button', { name: /Streaming|Searching/i })).toBeVisible({ timeout: 10_000 });
        await page.locator('.tenant-selector-dropdown').selectOption(credentials.tenant_b);
        await expect(page.locator('.tenant-selector-dropdown')).toHaveValue(credentials.tenant_b, { timeout: 10_000 });
        await expect(page.getByRole('button', { name: /Search/i })).toBeEnabled({ timeout: 15_000 });
        const afterSwitchText = await page.locator('main').innerText();
        log('tenant_switch_cancellation', {
            switched_to: credentials.tenant_b,
            stale_fact_visible_after_switch: afterSwitchText.includes(factToken),
        });
        expect(afterSwitchText).not.toContain(factToken);

        await test.info().attach('real-auth-flow-events', {
            body: JSON.stringify(events, null, 2),
            contentType: 'application/json',
        });
    });
});

async function waitForIngestionJob(page: Page, jobId: string, tenant: string) {
    let latest: { statusCode: number; body: { status?: string; progress?: number; error?: string; detail?: string; result?: { child_chunks?: number } } } | null = null;
    for (let attempt = 0; attempt < 180; attempt += 1) {
        latest = await page.evaluate(async ({ id, tenantId }) => {
            try {
                const response = await fetch(`/api/ingest/status/${id}`, {
                    credentials: 'include',
                    headers: { 'X-Tenant-ID': tenantId },
                });
                const body = await response.json().catch(() => ({}));
                return { statusCode: response.status, body };
            } catch (error) {
                return {
                    statusCode: 0,
                    body: {
                        status: 'transient_fetch_error',
                        error: error instanceof Error ? error.message : String(error),
                    },
                };
            }
        }, { id: jobId, tenantId: tenant });
        if (latest.body.status === 'completed' || latest.body.status === 'failed') {
            return latest;
        }
        await page.waitForTimeout(1_000);
    }
    return latest ?? { statusCode: 0, body: { status: 'missing' } };
}

async function queryContract(
    page: Page,
    query: string,
    tenant: string,
    factToken: string,
    topK = 5,
): Promise<QueryContract> {
    const cookies = await page.context().cookies(frontendUrl);
    const cookieHeader = cookies.map((cookie) => `${cookie.name}=${cookie.value}`).join('; ');
    let response: Response | null = null;
    let lastError: unknown = null;
    for (let attempt = 0; attempt < 5; attempt += 1) {
        try {
            response = await fetch(new URL('/v1/query', backendUrl), {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Tenant-ID': tenant,
                    Cookie: cookieHeader,
                },
                body: JSON.stringify({ query, tenant_id: tenant, top_k: topK }),
            });
            break;
        } catch (error) {
            lastError = error;
            await new Promise((resolve) => setTimeout(resolve, 1_000));
        }
    }
    if (!response) {
        throw new Error(lastError instanceof Error ? lastError.message : String(lastError));
    }
    const body = await response.json().catch(() => ({}));
    const evidence = body.evidence && typeof body.evidence === 'object' ? body.evidence : {};
    const results = Array.isArray(body.results) ? body.results : [];
    return {
        status: response.status,
        total_results: typeof body.total_results === 'number' ? body.total_results : 0,
        answer_status: typeof body.answer_status === 'string' ? body.answer_status : null,
        generation_status: typeof body.generation_status === 'string' ? body.generation_status : null,
        verification_status: typeof body.verification_status === 'string' ? body.verification_status : null,
        provider_model: body.answer_provider?.model ?? null,
        evidence_count: Object.keys(evidence).length,
        answer_has_text: typeof body.answer === 'string' && body.answer.length > 0,
        result_has_fact: results.some((result: { text?: string }) => typeof result.text === 'string' && result.text.includes(factToken)),
    };
}

function readCanonicalSnapshot(tenantId: string, factToken: string): CanonicalSnapshot {
    const code = String.raw`
import asyncio
import json
import os

import asyncpg

async def main():
    tenant_id = os.environ['THR_REAL_FLOW_TENANT_ID']
    fact_token = os.environ['THR_REAL_FLOW_FACT_TOKEN']
    conn = await asyncpg.connect(os.environ['THR_REAL_FLOW_ADMIN_DSN'])
    try:
        row = await conn.fetchrow(
            """
            SELECT
                (SELECT COUNT(*)::int FROM rag_documents WHERE tenant_id = $1) AS document_count,
                (SELECT COUNT(*)::int FROM rag_document_receipts WHERE tenant_id = $1) AS receipt_count,
                (SELECT COUNT(*)::int FROM rag_child_chunks WHERE tenant_id = $1) AS child_chunk_count,
                (SELECT COUNT(*)::int FROM rag_chunk_occurrences WHERE tenant_id = $1) AS occurrence_count,
                (SELECT COUNT(*)::int FROM rag_evidence_links WHERE tenant_id = $1) AS evidence_link_count,
                (SELECT COUNT(*)::int FROM rag_child_chunks WHERE tenant_id = $1 AND text ILIKE $2) AS fact_chunk_count
            """,
            tenant_id,
            f'%{fact_token}%',
        )
        statuses = await conn.fetch(
            """
            SELECT status
            FROM rag_document_receipts
            WHERE tenant_id = $1
            ORDER BY updated_at DESC NULLS LAST, created_at DESC NULLS LAST
            LIMIT 10
            """,
            tenant_id,
        )
        payload = dict(row)
        payload['tenant_id'] = tenant_id
        payload['receipt_statuses'] = [record['status'] for record in statuses]
        print(json.dumps(payload))
    finally:
        await conn.close()

asyncio.run(main())
`;
    const output = execFileSync('uv', ['run', '--no-sync', 'python', '-c', code], {
        cwd: repoRoot,
        encoding: 'utf8',
        env: {
            ...process.env,
            THR_REAL_FLOW_ADMIN_DSN: adminDsn ?? '',
            THR_REAL_FLOW_TENANT_ID: tenantId,
            THR_REAL_FLOW_FACT_TOKEN: factToken,
        },
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    return JSON.parse(output) as CanonicalSnapshot;
}
