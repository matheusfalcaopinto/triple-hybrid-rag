import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

const LLM_PROFILE_NAME = 'E2E Test LLM v2';
const EMBED_PROFILE_NAME = 'E2E Test Embedding v2';
const RERANK_PROFILE_NAME = 'E2E Test Reranker v2';
const PLACEHOLDER_API_KEY = 'test-api-key-v2-placeholder';

const UUID_PATTERN = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i;

async function openProviders(page: import('@playwright/test').Page) {
    await page.locator('nav.sidebar-nav').getByText('Providers', { exact: true }).click();
    await expect(page.locator('h2')).toContainText('LLM Providers');
}

async function createProfile(
    page: import('@playwright/test').Page,
    kind: 'llm' | 'embedding' | 'reranker',
    name: string,
    model: string,
) {
    await page.locator(`[data-testid="kind-tab-${kind}"]`).click();
    await expect(page.locator(`[data-testid="kind-tab-${kind}"]`)).toHaveClass(/active/);
    await page.locator('.catalog-card').first().getByText('Add Profile').click();
    await expect(page.locator('.modal')).toBeVisible();
    await page.locator('.modal input[placeholder="e.g. Production OpenAI"]').fill(name);
    await page.locator('.modal input[placeholder="https://api.openai.com/v1"]').fill('https://api.openai.com/v1');
    await page.locator('.modal input[placeholder="gpt-4.1-mini"]').fill(model);
    await page.locator('.modal input[placeholder="Enter API key"]').fill(PLACEHOLDER_API_KEY);
    if (kind === 'embedding') {
        await page.locator('.modal input[placeholder="1024"]').fill('768');
    }
    if (kind === 'reranker') {
        await page.locator('.modal input[placeholder="10"]').fill('5');
    }
    await page.getByRole('button', { name: 'Create Profile' }).click();
    await expect(page.locator('.profile-card').filter({ hasText: name })).toBeVisible({ timeout: 10_000 });
}

test.describe('Provider Cards v2', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
    });

    test('creates provider cards, checks readiness, activates LLM, and exposes provider config', async ({ page }) => {
        await page.goto('/');
        await openProviders(page);

        await expect(page.locator('[data-testid="kind-tab-llm"]')).toBeVisible();
        await expect(page.locator('[data-testid="kind-tab-embedding"]')).toBeVisible();
        await expect(page.locator('[data-testid="kind-tab-reranker"]')).toBeVisible();

        await createProfile(page, 'llm', LLM_PROFILE_NAME, 'gpt-4o-mini');

        await createProfile(page, 'embedding', EMBED_PROFILE_NAME, 'text-embedding-3-small');
        const embedCard = page.locator('.profile-card').filter({ hasText: EMBED_PROFILE_NAME });
        await expect(embedCard).toContainText('768d');

        await createProfile(page, 'reranker', RERANK_PROFILE_NAME, 'jina-reranker-v3');
        const rerankerCard = page.locator('.profile-card').filter({ hasText: RERANK_PROFILE_NAME });
        await expect(rerankerCard).toContainText('top 5');

        await page.locator('[data-testid="kind-tab-llm"]').click();
        const llmCard = page.locator('.profile-card').filter({ hasText: LLM_PROFILE_NAME });
        await llmCard.getByRole('button', { name: 'Check Readiness' }).click();
        await expect(llmCard.locator('.conditions-list')).toBeVisible({ timeout: 20_000 });
        await expect(llmCard.locator('.badge-success').filter({ hasText: 'Ready' })).toBeVisible();
        await llmCard.getByRole('button', { name: 'Activate' }).click();
        await expect(llmCard.locator('.badge-purple').filter({ hasText: 'Active' })).toBeVisible();

        await page.locator('nav.sidebar-nav').getByText('Configuration', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Configuration');
        await page.locator('.config-sidebar-item').filter({ hasText: 'Provider Selection' }).click();
        const configSelects = page.locator('[data-testid^="config-select-"]');
        await expect(configSelects).toHaveCount(2);

        await page.locator('nav.sidebar-nav').getByText('Model Admin', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Admin Model Setup');
        const modelGroupItems = page.locator('.config-sidebar-item');
        await expect(modelGroupItems).toHaveCount(1);
        await expect(modelGroupItems.first().locator('.config-sidebar-item-label')).toContainText(/llm/i);

        await openProviders(page);
        const bodyText = await page.locator('body').innerText();
        expect(bodyText).not.toMatch(UUID_PATTERN);
    });
});
