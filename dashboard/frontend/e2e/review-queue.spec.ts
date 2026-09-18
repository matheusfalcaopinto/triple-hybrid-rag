import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Review Queue — admin review queue page.
 */

test.describe('Review Queue', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/review\/queue(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ candidate_facts: [] }),
            });
        });
        await page.route(/\/v1\/review\/decide(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ candidate_fact: { fact_id: 'fact-1' } }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Review Queue page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Review Queue', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Review Queue');
    });
});
