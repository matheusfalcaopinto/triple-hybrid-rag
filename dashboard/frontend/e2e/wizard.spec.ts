import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Setup Wizard — multi-step wizard deploy page.
 */

test.describe('Setup Wizard (deploy)', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/wizard(?:\/.*)?(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ step: 1, completed: false }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Setup Wizard page and renders the wizard UI', async ({ page }) => {
        const setupWizardNav = page.locator('nav.sidebar-nav').getByText('Setup Wizard', { exact: true });
        await setupWizardNav.scrollIntoViewIfNeeded();
        await setupWizardNav.click();
        await expect(page.locator('h2, h1').first()).toBeVisible();
    });
});
