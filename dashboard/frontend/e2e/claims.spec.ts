import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Claims & Evidence — claim-evidence page.
 */

test.describe('Claims & Evidence', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/claims(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ claims: [], total: 0 }),
            });
        });
        await page.route(/\/v1\/claims\/[^/]+\/evidence(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ evidence: [], citations: [] }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Claim/Evidence page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Claim/Evidence', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Claims & Evidence');
    });
});
