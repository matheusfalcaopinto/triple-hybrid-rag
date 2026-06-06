import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Admin Model Setup — model admin page.
 */

test.describe('Admin Model Setup', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/admin\/models(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ models: [], audit_history: [] }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Model Admin page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Model Admin', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Admin Model Setup');
    });
});
