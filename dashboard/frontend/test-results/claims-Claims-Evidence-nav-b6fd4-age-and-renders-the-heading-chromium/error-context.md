# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: claims.spec.ts >> Claims & Evidence >> navigates to the Claim/Evidence page and renders the heading
- Location: e2e/claims.spec.ts:29:5

# Error details

```
Test timeout of 30000ms exceeded.
```

```
Error: locator.click: Test timeout of 30000ms exceeded.
Call log:
  - waiting for locator('nav.sidebar-nav').getByText('Claim/Evidence', { exact: true })
    - locator resolved to <span>Claim/Evidence</span>
  - attempting click action
    - waiting for element to be visible, enabled and stable
  - element was detached from the DOM, retrying

```

# Test source

```ts
  1  | import { test, expect } from '@playwright/test';
  2  | 
  3  | import { stubCommonRoutes } from './_fixtures';
  4  | 
  5  | /**
  6  |  * Claims & Evidence — claim-evidence page.
  7  |  */
  8  | 
  9  | test.describe('Claims & Evidence', () => {
  10 |     test.beforeEach(async ({ page }) => {
  11 |         await stubCommonRoutes(page);
  12 |         await page.route(/\/v1\/claims(?:\?.*)?$/, async (route) => {
  13 |             await route.fulfill({
  14 |                 status: 200,
  15 |                 contentType: 'application/json',
  16 |                 body: JSON.stringify({ claims: [], total: 0 }),
  17 |             });
  18 |         });
  19 |         await page.route(/\/v1\/claims\/[^/]+\/evidence(?:\?.*)?$/, async (route) => {
  20 |             await route.fulfill({
  21 |                 status: 200,
  22 |                 contentType: 'application/json',
  23 |                 body: JSON.stringify({ evidence: [], citations: [] }),
  24 |             });
  25 |         });
  26 |         await page.goto('/');
  27 |     });
  28 | 
  29 |     test('navigates to the Claim/Evidence page and renders the heading', async ({ page }) => {
> 30 |         await page.locator('nav.sidebar-nav').getByText('Claim/Evidence', { exact: true }).click();
     |                                                                                            ^ Error: locator.click: Test timeout of 30000ms exceeded.
  31 |         await expect(page.locator('h2')).toContainText('Claims & Evidence');
  32 |     });
  33 | });
  34 | 
```