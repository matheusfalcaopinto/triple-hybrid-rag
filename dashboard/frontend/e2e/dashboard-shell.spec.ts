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
            'Memory',
            'History',
            'Review Queue',
            'GPU Telemetry',
            'Setup Wizard',
            'Model Admin',
            'Providers',
            'Users',
            'Tenants',
            'Claim/Evidence',
            'Ontology',
            'Obsidian',
            'Operations',
            'HTMX',
        ];
        await expect(nav.locator('.nav-item > span')).toHaveText(expectedLabels);
    });

    test('lands on the Dashboard page (MetricsDashboard) by default', async ({ page }) => {
        await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible();
    });

    test('sidebar navigation is keyboard accessible', async ({ page }) => {
        const queryNav = page.getByRole('button', { name: 'Query Interface' });
        await queryNav.focus();
        await page.keyboard.press('Enter');

        await expect(page.locator('h2')).toContainText('Query Interface');
        await expect(queryNav).toHaveAttribute('aria-current', 'page');
    });
});
