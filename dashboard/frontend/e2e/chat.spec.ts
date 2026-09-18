import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Bidirectional Chat — multi-agent chat with SSE streaming.
 */

test.describe('Bidirectional Chat', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.route(/\/v1\/chat\/stream(?:\?.*)?$/, async (route) => {
            await route.fulfill({
                status: 200,
                contentType: 'text/event-stream',
                body: [
                    'event: token',
                    'data: {"token":"stubbed"}',
                    '',
                    'event: complete',
                    'data: {"answer":"stubbed chat answer"}',
                    '',
                    '',
                ].join('\n'),
            });
        });
        await page.goto('/');
    });

    test('navigates to the Chat page and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Bidirectional Chat');
    });

    test('discovers and submits dual-platform execution from the Chat workspace', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Chat', { exact: true }).click();

        await expect(page.getByRole('heading', { name: 'Dual-platform execution' })).toBeVisible();
        await expect(page.getByText('Platforms: planner, critic')).toBeVisible();

        await page.getByRole('button', { name: 'Run dual-platform' }).click();

        await expect(page.getByText('Dual-platform run failed · 2 platform results')).toBeVisible();
        await expect(page.getByRole('cell', { name: 'planner', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'critic', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'completed', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'failed', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'fixture critic platform failure', exact: true })).toBeVisible();
        await expect(page.getByText('Execution details')).toBeVisible();
    });
});
