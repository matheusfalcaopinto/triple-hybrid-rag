import { test, expect, type Page } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Retrieval (Query Interface) — smoke test.
 *
 * Stubs /api/retrieve so the search path can be exercised without a
 * running backend, and verifies the page renders and a basic search
 * returns a result card.
 */

async function stubRetrieve(page: Page) {
    await page.route(/\/api\/retrieve(?:\?.*)?$/, async (route) => {
        const request = route.request();
        if (request.method() !== 'POST') {
            return route.fallback();
        }
        const payload = request.postDataJSON() as { query?: string };
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
                query: payload.query ?? '',
                results: [
                    {
                        chunk_id: 'chunk-retrieval-smoke',
                        document_id: 'document-retrieval-smoke',
                        text: 'Stubbed retrieval result for query.',
                        lexical_score: 0.42,
                        semantic_score: 0.51,
                        graph_score: 0.18,
                        rrf_score: 0.37,
                        rerank_score: null,
                        final_score: 0.42,
                        metadata: {},
                    },
                ],
                total_results: 1,
                channels: { semantic: 1, lexical: 1, graph: 0 },
                generation_status: 'not_run',
                answer_status: 'retrieval_only',
                verification_status: 'not_run',
            }),
        });
    });
}

test.describe('Retrieval (Query Interface)', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
        await stubRetrieve(page);
        await page.goto('/');
    });

    test('navigates to the Query Interface and renders the heading', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Query Interface', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Query Interface');
    });

    test('search input + search button are visible on the retrieval page', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Query Interface', { exact: true }).click();
        await expect(page.locator('input[placeholder="Enter your query..."]')).toBeVisible();
        await expect(page.getByRole('button', { name: /Search/ })).toBeVisible();
    });

    test('submitting a query renders a result card from the stubbed /api/retrieve', async ({ page }) => {
        await page.locator('nav.sidebar-nav').getByText('Query Interface', { exact: true }).click();
        await page.locator('input[placeholder="Enter your query..."]').fill('smoke test query');
        await page.getByRole('button', { name: /Search/ }).click();
        await expect(page.locator('.result-card')).toBeVisible();
        await expect(page.locator('.result-card')).toContainText('Stubbed retrieval result');
    });
});
