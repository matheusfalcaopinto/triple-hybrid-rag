import { test, expect } from '@playwright/test';

import { stubCommonRoutes } from './_fixtures';

/**
 * Providers — LLM provider profiles page.
 */

async function openProviders(page: import('@playwright/test').Page) {
    await page.goto('/');
    await page.locator('nav.sidebar-nav').getByText('Providers', { exact: true }).click();
    await expect(page.locator('h2')).toContainText('LLM Providers');
}

test.describe('Providers', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
    });

    test('navigates to the Providers page and renders the heading', async ({ page }) => {
        await openProviders(page);
    });
});

test.describe('Structured output provider controls', () => {
    test.beforeEach(async ({ page }) => {
        await stubCommonRoutes(page);
    });

    test('generates structured output through the active tenant provider contract', async ({ page }) => {
        await openProviders(page);

        await page.getByLabel('Prompt').fill('Return a fixture answer');
        await page.getByRole('button', { name: 'Generate structured output' }).click();

        await expect(page.getByText('schema valid')).toBeVisible();
        await expect(page.getByText('output valid')).toBeVisible();
        await expect(page.getByText('qwen2.5:1.5b')).toBeVisible();
        await expect(page.getByText('"answer": "structured:default:Return a fixture answer"', { exact: false })).toBeVisible();
    });

    test('surfaces structured output backend validation errors explicitly', async ({ page }) => {
        await openProviders(page);

        await page.getByLabel('Prompt').fill('backend validation error');
        await page.getByRole('button', { name: 'Generate structured output' }).click();

        await expect(page.getByText('invalid_structured_output_request')).toBeVisible();
        await expect(page.getByText('Structured output request failed.')).toBeVisible();
    });

    test('cancels structured output and clears stale results on tenant change', async ({ page }) => {
        await openProviders(page);

        await page.getByLabel('Prompt').fill('Return tenant scoped output');
        await page.getByRole('button', { name: 'Generate structured output' }).click();
        await expect(page.getByText('structured:default:Return tenant scoped', { exact: false })).toBeVisible();

        await page.getByLabel('Prompt').fill('slow structured output');
        await page.getByRole('button', { name: 'Generate structured output' }).click();
        await expect(page.getByRole('button', { name: 'Generating...' })).toBeVisible();
        await page.getByRole('button', { name: 'Cancel structured output' }).click();
        await expect(page.getByText('Structured output request cancelled.')).toBeVisible();

        await page.getByLabel('Prompt').fill('Return tenant scoped output again');
        await page.getByRole('button', { name: 'Generate structured output' }).click();
        await expect(page.getByText('structured:default:Return tenant scoped', { exact: false })).toBeVisible();
        await page.locator('.tenant-selector-dropdown').selectOption('tenant-a');
        await expect(page.getByText('structured:default:Return tenant scoped', { exact: false })).toHaveCount(0);
    });
});
