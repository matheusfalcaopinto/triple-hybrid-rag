import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Providers — LLM provider profiles page.
 */

test.describe('Providers', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.goto('/');
    });

    test('navigates to the Providers page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Providers', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('LLM Providers');
    });
});
