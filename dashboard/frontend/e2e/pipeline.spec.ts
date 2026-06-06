import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Pipeline Editor — pipeline export/flow editor page.
 */

test.describe('Pipeline Editor (export)', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/pipeline(?:\/export)?(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ nodes: [], edges: [] }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Pipeline Editor page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Pipeline Editor', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Pipeline Flow Editor');
    });
});
