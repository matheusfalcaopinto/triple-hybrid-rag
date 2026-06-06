import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Bidirectional Chat — multi-agent chat with SSE streaming.
 */

test.describe('Bidirectional Chat', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/chat\/session(?:\/[^/]+)?(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ session_id: 'stubbed-session', messages: [] }),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Chat page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Bidirectional Chat');
    });
});
