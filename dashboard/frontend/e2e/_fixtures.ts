/**
 * Shared Playwright fixtures and route stubs.
 *
 * Many dashboard pages issue background fetches (e.g. /api/metrics for the
 * initial Dashboard view) on mount. If those requests go to a backend that
 * is not running, they fail with 500 and the page crashes before any of our
 * `test()` bodies can interact with it. To make every spec self-contained
 * (no live backend required), this module exports a `stubCommonRoutes`
 * helper that registers a complete set of route handlers for the endpoints
 * each page needs to mount.
 *
 * Each spec should call `await stubCommonRoutes(page)` inside its
 * `test.beforeEach` before `page.goto('/')`.
 */

import type { Page } from '@playwright/test';

const METRICS_BODY = JSON.stringify({
    database: {
        documents: 0,
        chunks: 0,
        entities: 0,
        relations: 0,
        parent_chunks: 0,
        child_chunks: 0,
    },
    config: {
        rag_enabled: true,
        lexical_enabled: true,
        semantic_enabled: true,
        graph_enabled: true,
        rerank_enabled: true,
        hyde_enabled: true,
        query_expansion_enabled: true,
        diversity_enabled: true,
        ocr_enabled: false,
        ocr_mode: 'auto',
    },
    ingestion_jobs: { total: 0, pending: 0, processing: 0, completed: 0, failed: 0 },
});

const SESSION_BODY = JSON.stringify({
    tenant_id: 'default',
    tenants: [
        { id: 'default', label: 'Default Tenant' },
        { id: 'tenant-a', label: 'Tenant A — Research' },
    ],
});

const PROVIDERS_BODY = JSON.stringify({
    profiles: [],
    total: 0,
});

/**
 * Register the common route stubs every spec needs to mount the dashboard
 * shell without a running backend. This MUST be called before `page.goto`.
 */
export async function stubCommonRoutes(page: Page): Promise<void> {
    await page.route(/\/api\/metrics(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: METRICS_BODY,
        });
    });

    await page.route(/\/api\/session\/current(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: SESSION_BODY,
        });
    });

    await page.route(/\/v1\/llm\/profiles(?:\?.*)?$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: PROVIDERS_BODY,
        });
    });
}
