# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: analytics.spec.ts >> Analytics >> navigates to the Analytics page and renders the heading
- Location: e2e/analytics.spec.ts:27:5

# Error details

```
Test timeout of 30000ms exceeded.
```

```
Error: locator.click: Test timeout of 30000ms exceeded.
Call log:
  - waiting for locator('nav.sidebar-nav').getByText('Analytics', { exact: true })
    - locator resolved to <span>Analytics</span>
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
  6  |  * Analytics — analytics engine page.
  7  |  */
  8  | 
  9  | test.describe('Analytics', () => {
  10 |     test.beforeEach(async ({ page }) => {
  11 |         await stubCommonRoutes(page);
  12 |         await page.route(/\/v1\/analytics\/engines(?:\?.*)?$/, async (route) => {
  13 |             await route.fulfill({
  14 |                 status: 200,
  15 |                 contentType: 'application/json',
  16 |                 body: JSON.stringify({
  17 |                     engines: [
  18 |                         { id: 'monte_carlo', name: 'Monte Carlo', status: 'available' },
  19 |                         { id: 'bayesian', name: 'Bayesian', status: 'available' },
  20 |                     ],
  21 |                 }),
  22 |             });
  23 |         });
  24 |         await page.goto('/');
  25 |     });
  26 | 
  27 |     test('navigates to the Analytics page and renders the heading', async ({ page }) => {
> 28 |         await page.locator('nav.sidebar-nav').getByText('Analytics', { exact: true }).click();
     |                                                                                       ^ Error: locator.click: Test timeout of 30000ms exceeded.
  29 |         await expect(page.locator('h2')).toContainText(/Analytics/);
  30 |     });
  31 | });
  32 | 
```