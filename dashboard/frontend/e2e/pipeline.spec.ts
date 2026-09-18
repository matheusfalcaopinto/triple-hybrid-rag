import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Pipeline Editor — pipeline export/flow editor page.
 */

test.describe('Pipeline Editor (export)', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/pipelines\/export(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    version: 'dashboard-pipeline/v1',
                    nodes: [],
                    edges: [],
                    created_at: '2026-01-01T00:00:00Z',
                    source: 'dashboard-pipeline-editor',
                    artifact_id: 'pipeline-test',
                    status: 'valid',
                    warnings: [],
                }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Pipeline Editor page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Pipeline Editor', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Pipeline Flow Editor');
    });
});
