import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Dashboard shell — landing page smoke test.
 *
 * Verifies that the Sidebar (shell) renders with all nav labels and that
 * the default `Dashboard` page (MetricsDashboard) is the initial view.
 */

test.describe('Dashboard shell', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.goto('/');
    });

    test('renders the sidebar shell with the brand and tenant selector', async ({ page }) => {
        await expect(page.locator('.sidebar-logo h1')).toHaveText('Triple-Hybrid-RAG');
        await expect(page.locator('.sidebar-tenant')).toBeVisible();
    });

    test('shows every navigation label from Sidebar.tsx', async ({ page }) => {
        // Scope assertions to the sidebar nav so they don't collide with
        // content (e.g. an `<h2>Dashboard</h2>` on the page itself when
        // we're already on the Dashboard page).
        const nav = page.locator('nav.sidebar-nav');
        const expectedLabels = [
            'Dashboard',
            'Configuration',
            'File Ingestion',
            'Query Interface',
            'RAG Studio',
            'Database Browser',
            'Graph Visualization',
            'Analytics',
            'Pipeline Editor',
            'Chat',
            'History',
            'Review Queue',
            'GPU Telemetry',
            'Setup Wizard',
            'Model Admin',
            'Providers',
            'Claim/Evidence',
        ];
        for (const label of expectedLabels) {
            await expect(nav.getByText(label, { exact: true })).toBeVisible();
        }
    });

    test('lands on the Dashboard page (MetricsDashboard) by default', async ({ page }) => {
        await expect(page.locator('h2')).toContainText('Dashboard');
    });
});
