import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

test.describe('Operations and governance dashboard', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Operations', { exact: true }).click();
    });

    test('shows observed governance, provider, MCP, request-id, and worker contracts', async ({ page }) => {
        await expect(page.getByRole('heading', { name: 'Operations & Governance' })).toBeVisible();
        await expect(page.getByText('Contract governance-api.v1')).toBeVisible();
        await expect(page.getByText('governance-report:lint:fixture')).toBeVisible();
        await expect(page.getByText('req-fixture-operations')).toBeVisible();
        await expect(page.getByText('rag_mcp_enabled').first()).toBeVisible();
        await expect(page.getByText('rag_llm_cost_routing_enabled').first()).toBeVisible();
        await expect(page.getByRole('cell', { name: 'llm' })).toBeVisible();
        await expect(page.getByText('docker available').first()).toBeVisible();
        await expect(page.getByRole('heading', { name: 'MCP status endpoint' })).toBeVisible();
        await expect(page.getByText('/v1/mcp/status')).toBeVisible();
        await expect(page.getByRole('heading', { name: 'TLS status endpoint' })).toBeVisible();
        await expect(page.getByText('fixture', { exact: true })).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Rate-limit status endpoint' })).toBeVisible();
        await expect(page.getByText('tenant:default')).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Langfuse observability' })).toBeVisible();
        await expect(page.getByText('local,otel,langfuse').first()).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Vault governance' })).toBeVisible();
        await expect(page.getByText('policy rules')).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Docker runtime' })).toBeVisible();
        await expect(page.getByText('graph, ingestion, retrieval')).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Dual-platform execution' })).toBeVisible();
        await expect(page.getByText('planner, critic')).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Governance redaction preview' })).toBeVisible();
        await expect(page.getByRole('heading', { name: 'Durable workflow controls' })).toBeVisible();
        await expect(page.getByText('verified connection')).toBeVisible();
    });

    test('runs and reloads a persisted governance report with findings', async ({ page }) => {
        await page.getByLabel('Command').selectOption('graph-check');
        await page.getByRole('button', { name: 'Run persisted report' }).click();

        await expect(page.getByText('governance-report:graph-check:new persisted: fail')).toBeVisible();
        await expect(page.getByText('Orphan graph relation found')).toBeVisible();

        await page.getByRole('button', { name: 'Reload', exact: true }).click();
        await expect(page.getByText('Reloaded governance-report:graph-check:new')).toBeVisible();
    });

    test('previews redaction, saves exposed provider routing settings, and controls workers', async ({ page }) => {
        await page.getByRole('button', { name: 'Submit workflow job' }).click();
        await expect(page.getByText(/Workflow job dashboard:/)).toBeVisible();
        await page.getByRole('button', { name: 'Reload workflow' }).click();
        await expect(page.getByText(/reloaded: pending/)).toBeVisible();
        await page.getByRole('button', { name: 'Retry workflow' }).click();
        await expect(page.getByText(/retry: pending/)).toBeVisible();
        await page.getByRole('button', { name: 'Cancel workflow' }).click();
        await expect(page.getByText(/cancel: cancelled/)).toBeVisible();

        await page.getByRole('button', { name: 'Preview redaction' }).click();
        await expect(page.getByText('Redaction preview returned server policy output')).toBeVisible();
        await expect(page.getByText('"api_key": "[redacted]"', { exact: false })).toBeVisible();

        await page.getByRole('button', { name: 'Run vault governance report' }).click();
        await expect(page.getByText('Vault governance report returned pass')).toBeVisible();
        await expect(page.getByText('report id').first()).toBeVisible();
        await expect(page.getByRole('button', { name: 'vault-governance-report:pass:2 pass' })).toBeVisible();
        await page.getByRole('button', { name: 'Reload selected vault report' }).click();
        await expect(page.getByText('Reloaded vault governance report vault-governance-report:pass:2')).toBeVisible();
        await expect(page.getByText('Selected vault report evidence')).toBeVisible();
        await expect(page.getByText('"status": "pass"', { exact: false }).first()).toBeVisible();

        await page.getByRole('button', { name: 'Load Langfuse report' }).click();
        await expect(page.getByText('Langfuse report loaded without external export')).toBeVisible();
        await expect(page.getByText('"trace_count": 2', { exact: false })).toBeVisible();

        await page.getByRole('button', { name: 'Preview Langfuse export' }).click();
        await expect(page.getByText('Langfuse export preview hashed sha256:langfuse-preview-fixture')).toBeVisible();
        await expect(page.getByText('"api_key": "[redacted]"', { exact: false }).last()).toBeVisible();
        await expect(page.getByText('"external_export_attempted": false', { exact: false }).last()).toBeVisible();

        const cheapModel = page.getByLabel('rag_llm_cheap_model');
        await cheapModel.fill('updated-cheap-model');
        await page.getByRole('button', { name: 'Save exposed routing settings' }).click();
        await expect(page.getByText('Runtime settings saved through /api/config')).toBeVisible();
        await expect(page.getByText('updated-cheap-model')).toBeVisible();

        await page.getByRole('button', { name: 'Drain', exact: true }).click();
        await expect(page.getByText('Worker runtime drain request completed')).toBeVisible();
        await expect(page.getByText('drained')).toBeVisible();

        await page.getByRole('button', { name: 'Resume', exact: true }).click();
        await expect(page.getByText('Worker runtime resume request completed')).toBeVisible();
        await expect(page.getByText('healthy', { exact: true }).first()).toBeVisible();

        await page.getByRole('button', { name: 'Drain Docker runtime' }).click();
        await expect(page.getByText('Docker runtime drain request completed')).toBeVisible();
        await expect(page.getByText('drained')).toBeVisible();

        await page.getByRole('button', { name: 'Resume Docker runtime' }).click();
        await expect(page.getByText('Docker runtime resume request completed')).toBeVisible();
        await expect(page.getByText('healthy', { exact: true }).first()).toBeVisible();

        await page.getByRole('button', { name: 'Run selected platforms' }).click();
        await expect(page.getByText('Dual-platform run returned 1 platform result')).toBeVisible();
        await expect(page.getByRole('cell', { name: 'planner', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'completed', exact: true })).toBeVisible();
    });
    test('validates and submits selected dual-platform targets with per-platform status', async ({ page }) => {
        const dualPlatformCard = page
            .locator('.card', { has: page.getByRole('heading', { name: 'Dual-platform execution' }) })
            .first();

        await expect(dualPlatformCard.getByLabel('planner')).toBeChecked();
        await dualPlatformCard.getByLabel('planner').uncheck();
        await page.getByRole('button', { name: 'Run selected platforms' }).click();
        await expect(page.getByText('Select at least one dual-platform target')).toBeVisible();

        await dualPlatformCard.getByLabel('planner').check();
        await dualPlatformCard.getByLabel('critic').check();
        await dualPlatformCard.getByLabel('Objective').fill('   ');
        await page.getByRole('button', { name: 'Run selected platforms' }).click();
        await expect(page.getByText('Dual-platform objective is required')).toBeVisible();

        await dualPlatformCard.getByLabel('Objective').fill('Run both registered local fixture platforms.');
        const runRequestPromise = page.waitForRequest((request) => request.url().endsWith('/v1/agents/dual-platform/runs'));
        await page.getByRole('button', { name: 'Run selected platforms' }).click();
        const requestBody = runRequestPromise.then((request) => request.postDataJSON() as { tasks: Array<{ task_id: string; platform: string; objective: string }> });

        await expect(page.getByText('Dual-platform run returned platform failures; inspect per-platform status')).toBeVisible();
        await expect(page.getByRole('cell', { name: 'planner', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'critic', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'fixture critic platform failure', exact: true })).toBeVisible();

        const payload = await requestBody;
        expect(payload.tasks.map((task) => task.platform).sort()).toEqual(['critic', 'planner']);
        expect(new Set(payload.tasks.map((task) => task.task_id)).size).toBe(2);
        expect(payload.tasks.every((task) => task.objective === 'Run both registered local fixture platforms.')).toBe(true);
    });


    test('treats empty dual-platform backend results as a failed run', async ({ page }) => {
        const dualPlatformCard = page
            .locator('.card', { has: page.getByRole('heading', { name: 'Dual-platform execution' }) })
            .first();

        await dualPlatformCard.getByLabel('Objective').fill('malformed fixture result');
        await page.getByRole('button', { name: 'Run selected platforms' }).click();
        await expect(page.getByText('Dual-platform run returned platform failures; inspect per-platform status')).toBeVisible();
        await expect(page.getByText('Dual-platform run returned 1 platform result')).toHaveCount(0);
    });


    test('treats success false with null platform error as a failed run', async ({ page }) => {
        const dualPlatformCard = page
            .locator('.card', { has: page.getByRole('heading', { name: 'Dual-platform execution' }) })
            .first();

        await dualPlatformCard.getByLabel('Objective').fill('null error fixture result');
        await page.getByRole('button', { name: 'Run selected platforms' }).click();
        await expect(page.getByText('Dual-platform run returned platform failures; inspect per-platform status')).toBeVisible();
        await expect(page.getByRole('cell', { name: 'failed', exact: true })).toBeVisible();
        await expect(page.getByRole('cell', { name: 'not reported', exact: true })).toBeVisible();
        await expect(page.getByText('Dual-platform run returned 1 platform result')).toHaveCount(0);
    });

});
