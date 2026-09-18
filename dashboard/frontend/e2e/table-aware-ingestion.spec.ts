import { expect, test, type Page } from '@playwright/test';

import { setStubConfigValue, stubCommonRoutes } from './_fixtures';

type JobResult = Record<string, unknown>;

function ingestionJob(jobId: string, fileName: string, status: string, result?: JobResult, error?: string) {
    return {
        job_id: jobId,
        status,
        file_name: fileName,
        file_type: 'pdf',
        progress: status === 'completed' || status === 'failed' ? 1 : 0.45,
        stages: [{ name: 'table_extraction', status: status === 'processing' ? 'running' : status, items_processed: 1 }],
        result,
        error,
        created_at: '2026-01-01T00:00:00Z',
        updated_at: '2026-01-01T00:00:01Z',
    };
}

async function stubJobs(page: Page, jobs: ReturnType<typeof ingestionJob>[]) {
    await page.route(/\/api\/ingest\/jobs(?:\?.*)?$/, async (route) => {
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ jobs }) });
    });
    await page.route(/\/api\/ingest\/status\/[^/?]+(?:\?.*)?$/, async (route) => {
        const jobId = route.request().url().split('/').pop()?.split('?')[0];
        const job = jobs.find((candidate) => candidate.job_id === jobId) ?? jobs[0];
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(job) });
    });
    await page.route(/\/v1\/ingestion\/capabilities(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({ code_aware: { enabled: true }, feed_ingestion: { enabled: true } }),
        });
    });
}

async function openFileIngestion(page: Page) {
    await page.goto('/');
    await page.getByRole('button', { name: 'File Ingestion' }).click();
    await expect(page.getByRole('heading', { name: 'File Upload' })).toBeVisible();
}

test.describe('Table-aware ingestion results', () => {
    test('shows enabled table extraction counts and previews from job metadata', async ({ page }) => {
        await stubCommonRoutes(page);
        await stubJobs(page, [
            ingestionJob('table-job-1', 'tables.pdf', 'completed', {
                child_chunks: 4,
                table_extraction: {
                    status: 'completed',
                    table_count: 1,
                    tables: [
                        {
                            table_id: 'table-2-0',
                            page_number: 2,
                            source_format: 'pdf',
                            table: { headers: ['Metric', 'Value'], rows: [['Recall', '0.91']] },
                            text: 'Metric | Value\nRecall | 0.91',
                        },
                    ],
                },
            }),
        ]);

        await openFileIngestion(page);

        await expect(page.getByRole('heading', { name: 'Table-aware extraction' })).toBeVisible();
        await expect(page.getByText('Enabled', { exact: true })).toBeVisible();
        await expect(page.getByText('tables.pdf')).toBeVisible();
        await expect(page.getByText('Table Extraction', { exact: true })).toBeVisible();
        await expect(page.getByText('1 table detected')).toBeVisible();
        await expect(page.getByText('table-2-0 · page 2 · pdf')).toBeVisible();
        await expect(page.getByText('Metric | Value')).toBeVisible();
        await expect(page.getByText('Recall | 0.91')).toBeVisible();
        await expect(page.getByText('Tables', { exact: true })).toBeVisible();
    });

    test('shows tenant config disabled state and skipped table extraction reason', async ({ page }) => {
        await stubCommonRoutes(page);
        setStubConfigValue('rag_semantic_chunking_preserve_tables', false);
        await stubJobs(page, [
            ingestionJob('table-job-skipped', 'flag-off.pdf', 'completed', {
                child_chunks: 1,
                table_extraction: {
                    status: 'skipped',
                    reason: 'rag_semantic_chunking_preserve_tables=false',
                },
            }),
        ]);

        await openFileIngestion(page);

        await expect(page.getByText('Disabled', { exact: true })).toBeVisible();
        await expect(page.getByText(/Table previews will be skipped/)).toBeVisible();
        await expect(page.getByText('skipped', { exact: true })).toBeVisible();
        await expect(page.getByText('rag_semantic_chunking_preserve_tables=false')).toBeVisible();
    });

    test('renders zero-table and failed table extraction outcomes explicitly', async ({ page }) => {
        await stubCommonRoutes(page);
        await stubJobs(page, [
            ingestionJob('table-job-zero', 'no-tables.pdf', 'completed', {
                child_chunks: 2,
                table_extraction: { status: 'completed', table_count: 0, tables: [] },
            }),
            ingestionJob('table-job-error', 'bad-table.pdf', 'failed', {
                table_extraction: { status: 'failed', error: 'table parser failed on page 3' },
            }, 'table parser failed on page 3'),
        ]);

        await openFileIngestion(page);

        await expect(page.getByText('no-tables.pdf')).toBeVisible();
        await expect(page.getByText('No tables detected in this document.')).toBeVisible();
        await expect(page.getByText('0 tables detected').first()).toBeVisible();
        await expect(page.getByText('bad-table.pdf')).toBeVisible();
        await expect(page.getByText('table parser failed on page 3').first()).toBeVisible();
    });

    test('shows loading state while table extraction is still running', async ({ page }) => {
        await stubCommonRoutes(page);
        await stubJobs(page, [
            ingestionJob('table-job-running', 'running-tables.pdf', 'processing', {
                table_extraction: { status: 'running', table_count: 0, tables: [] },
            }),
        ]);

        await openFileIngestion(page);

        await expect(page.getByText('running-tables.pdf')).toBeVisible();
        await expect(page.getByText('Extracting table structure…')).toBeVisible();
    });
});
