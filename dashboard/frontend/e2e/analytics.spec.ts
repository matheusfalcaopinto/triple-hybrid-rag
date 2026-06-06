import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Analytics — analytics engine page.
 */

test.describe('Analytics', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/analytics\/engines(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({
                    engines: [
                        { id: 'monte_carlo', name: 'Monte Carlo', status: 'available' },
                        { id: 'bayesian', name: 'Bayesian', status: 'available' },
                    ],
                }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Analytics page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
        await expect(page.locator('h2')).toContainText(/Analytics/);
    });
});
