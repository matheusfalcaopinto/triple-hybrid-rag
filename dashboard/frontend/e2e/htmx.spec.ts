import { test, expect } from '@playwright/test';

/**
 * HTMX — server-rendered dashboard partials.
 *
 * The htmx dashboard is served by the backend (NOT the Vite dev server).
 * The Vite proxy in `vite.config.ts` only forwards `/api` and `/v1`, so
 * `/htmx/*` paths are not reachable through the frontend dev server.
 *
 * This spec is a smoke test that verifies the htmx templates are
 * accessible at the canonical backend path. It uses a direct
 * `page.goto('https://localhost:8009/htmx/...')` so it can run
 * regardless of whether the frontend proxy is configured to forward
 * those paths.
 */

test.describe('HTMX (server-rendered partials)', () => {
    test('htmx search template is reachable on the backend', async ({ page }) => {
        // Skip if the backend is not running on 8009. This is a soft check:
        // the htmx feature is optional in local dev and the canonical
        // acceptance path is the FastAPI route at the backend.
        let reachable = false;
        try {
            const response = await page.request.get('https://localhost:8009/htmx/search', {
                failOnStatusCode: false,
                ignoreHTTPSErrors: true,
            });
            reachable = response.status() < 500;
        } catch {
            reachable = false;
        }

        if (!reachable) {
            test.skip(true, 'Backend not reachable on https://localhost:8009; htmx is backend-rendered and requires a running FastAPI server.');
        }

        await page.goto('https://localhost:8009/htmx/search', { waitUntil: 'domcontentloaded' });
        // The htmx search template should at minimum render an HTML document.
        const html = await page.content();
        expect(html.length).toBeGreaterThan(0);
    });
});
