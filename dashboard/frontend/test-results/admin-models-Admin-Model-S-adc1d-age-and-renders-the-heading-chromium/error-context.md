# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: admin-models.spec.ts >> Admin Model Setup >> navigates to the Model Admin page and renders the heading
- Location: e2e/admin-models.spec.ts:22:5

# Error details

```
Test timeout of 30000ms exceeded.
```

```
Error: locator.click: Test timeout of 30000ms exceeded.
Call log:
  - waiting for locator('nav.sidebar-nav').getByText('Model Admin', { exact: true })
    - locator resolved to <span>Model Admin</span>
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
  6  |  * Admin Model Setup — model admin page.
  7  |  */
  8  | 
  9  | test.describe('Admin Model Setup', () => {
  10 |     test.beforeEach(async ({ page }) => {
  11 |         await stubCommonRoutes(page);
  12 |         await page.route(/\/v1\/admin\/models(?:\?.*)?$/, async (route) => {
  13 |             await route.fulfill({
  14 |                 status: 200,
  15 |                 contentType: 'application/json',
  16 |                 body: JSON.stringify({ models: [], audit_history: [] }),
  17 |             });
  18 |         });
  19 |         await page.goto('/');
  20 |     });
  21 | 
  22 |     test('navigates to the Model Admin page and renders the heading', async ({ page }) => {
> 23 |         await page.locator('nav.sidebar-nav').getByText('Model Admin', { exact: true }).click();
     |                                                                                         ^ Error: locator.click: Test timeout of 30000ms exceeded.
  24 |         await expect(page.locator('h2')).toContainText('Admin Model Setup');
  25 |     });
  26 | });
  27 | 
```