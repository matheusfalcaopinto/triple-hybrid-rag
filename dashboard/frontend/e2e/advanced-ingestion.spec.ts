import { expect, test, type Page } from '@playwright/test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { stubCommonRoutes } from './_fixtures';

function completedJob(jobId: string, fileName: string, fileType: string, result: Record<string, number | string>) {
    return {
        job_id: jobId,
        status: 'completed',
        file_name: fileName,
        file_type: fileType,
        progress: 1,
        stages: [{ name: 'Persist source', status: 'completed', items_processed: 1 }],
        result,
        created_at: '2026-01-01T00:00:00Z',
        updated_at: '2026-01-01T00:00:01Z',
    };
}

async function stubAdvancedIngestion(page: Page) {
    await page.route(/\/api\/ingest\/jobs(?:\?.*)?$/, async (route) => {
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ jobs: [] }) });
    });

    await page.route(/\/api\/ingest\/status\/[^/?]+(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify(completedJob('status-job', 'status.txt', 'txt', { child_chunks: 1 })),
        });
    });

    await page.route(/\/v1\/ingestion\/capabilities(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                code_aware: { enabled: true },
                feed_ingestion: { enabled: true },
            }),
        });
    });

    await page.route(/\/v1\/ingestion\/code(?:\?.*)?$/, async (route) => {
        const request = route.request();
        expect(request.method()).toBe('POST');
        expect(request.headers()['x-tenant-id']).toBeTruthy();
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                job_id: 'code-job-1',
                job: {
                    job_id: 'code-job-1',
                    status: 'completed',
                    file_name: 'repo.zip',
                    file_type: 'code',
                    progress: 1,
                    stages: [{ name: 'Persist source', status: 'completed', items_processed: 1 }],
                    created_at: '2026-01-01T00:00:00Z',
                    updated_at: '2026-01-01T00:00:01Z',
                },
                result: {
                    record_counts: {
                        rag_code_files: 3,
                        rag_code_symbols: 7,
                        rag_child_chunks: 5,
                    },
                },
            }),
        });
    });

    await page.route(/\/v1\/ingestion\/feeds(?:\?.*)?$/, async (route) => {
        await route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) });
    });

    await page.route(/\/v1\/ingestion\/feeds\/poll(?:\?.*)?$/, async (route) => {
        const payload = route.request().postDataJSON() as { feed_urls?: string[]; collection?: string; max_items?: number };
        if (payload.feed_urls?.some(url => url.includes('blocked.example.test'))) {
            await route.fulfill({
                status: 422,
                contentType: 'application/json',
                body: JSON.stringify({ detail: { reason: 'unsafe_feed_url', error: 'feed URL is not permitted by backend policy' } }),
            });
            return;
        }
        expect(payload.feed_urls).toEqual(['https://feeds.example.test/rss.xml']);
        expect(payload.collection).toBe('feeds-ci');
        expect(payload.max_items).toBe(2);
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                job_id: 'feed-job-1',
                job: {
                    job_id: 'feed-job-1',
                    status: 'completed',
                    file_name: 'https://feeds.example.test/rss.xml',
                    file_type: 'feed',
                    progress: 1,
                    stages: [{ name: 'Poll feed', status: 'completed', items_processed: 2 }],
                    created_at: '2026-01-01T00:00:00Z',
                    updated_at: '2026-01-01T00:00:01Z',
                },
                summary: {
                    items_total: 2,
                    items_accepted: 2,
                },
                result: {
                    child_chunks: 4,
                },
            }),
        });
    });
}

test.describe('Advanced ingestion controls', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await stubAdvancedIngestion(page);
        await page.goto('/');
        await page.getByRole('button', { name: 'File Ingestion' }).click();
    });

    test('submits explicit code bundles and feed URLs through backend contracts', async ({ page }) => {
        await expect(page.getByRole('heading', { name: 'Advanced Sources' })).toBeVisible();
        await expect(page.getByText('Local filesystem paths are not submitted from the frontend.')).toBeVisible();

        const tempDir = mkdtempSync(path.join(tmpdir(), 'thr-code-bundle-'));
        const bundlePath = path.join(tempDir, 'repo.zip');
        writeFileSync(bundlePath, 'synthetic zip payload for frontend contract test');

        await page.locator('#code-bundle').setInputFiles(bundlePath);
        await page.getByRole('button', { name: 'Start code ingestion' }).click();
        await expect(page.getByText('repo.zip', { exact: true })).toBeVisible();
        await expect(page.getByText('Files', { exact: true })).toBeVisible();
        await expect(page.getByText('Symbols', { exact: true })).toBeVisible();
        await expect(page.getByText('7', { exact: true })).toBeVisible();

        await page.locator('#feed-url').fill('https://feeds.example.test/rss.xml');
        await page.locator('#feed-collection').fill('feeds-ci');
        await page.locator('#feed-config').fill('{"max_items": 2}');
        await page.getByRole('button', { name: 'Start feed ingestion' }).click();
        await expect(page.getByText('https://feeds.example.test/rss.xml', { exact: true })).toBeVisible();
        await expect(page.getByText('Feed items', { exact: true })).toBeVisible();
        await expect(page.getByText('Documents', { exact: true })).toBeVisible();
    });

    test('blocks unsafe frontend inputs and surfaces backend feature errors', async ({ page }) => {
        await page.locator('#feed-url').fill('file:///etc/passwd');
        await page.getByRole('button', { name: 'Start feed ingestion' }).click();
        await expect(page.getByText('Feed URL must be an explicit http:// or https:// URL.')).toBeVisible();

        await page.locator('#feed-url').fill('https://blocked.example.test/rss.xml');
        await page.getByRole('button', { name: 'Start feed ingestion' }).click();
        await expect(page.getByText('feed URL is not permitted by backend policy')).toBeVisible();
    });
});
