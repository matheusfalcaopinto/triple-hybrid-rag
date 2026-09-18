import { test, expect } from '@playwright/test';
import { loginAs } from './_fixtures';

const MEMBER_CREDS = { email: 'test@example.com', password: 'test-password-123' };
const ADMIN_NO_TENANTS = { email: 'admin@test.local', password: 'test-password-123' };

test.describe('Auth Login', () => {
  test('valid member credentials load the workspace with membership tenants', async ({ page }) => {
    await loginAs(page, MEMBER_CREDS.email, MEMBER_CREDS.password);

    await expect(page.locator('.sidebar')).toBeVisible();
    await expect(page.locator('.tenant-selector-dropdown')).toContainText('Default Tenant');
  });

  test('invalid password shows error', async ({ page }) => {
    await loginAs(page, MEMBER_CREDS.email, 'wrong-password');
    await expect(page.locator('.error-message')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('.login-form')).toBeVisible();
  });

  test('nonexistent email shows same error', async ({ page }) => {
    await loginAs(page, 'noone@test.local', 'anything');
    await expect(page.locator('.error-message')).toBeVisible({ timeout: 10000 });
  });

  test('logout returns to login page', async ({ page }) => {
    await loginAs(page, MEMBER_CREDS.email, MEMBER_CREDS.password);
    await expect(page.locator('.sidebar')).toBeVisible();
    await page.locator('text=Logout').first().click();
    await expect(page.locator('.login-form')).toBeVisible();
  });

  test('session persists across reload', async ({ page }) => {
    await loginAs(page, MEMBER_CREDS.email, MEMBER_CREDS.password);
    await page.reload();
    await expect(page.locator('.sidebar')).toBeVisible();
    await expect(page.locator('.tenant-selector-dropdown')).toContainText('Tenant A Research');
  });

  test('authenticated user without memberships cannot gain tenant authorization from the shell', async ({ page }) => {
    await loginAs(page, ADMIN_NO_TENANTS.email, ADMIN_NO_TENANTS.password);

    await expect(page.locator('.sidebar')).toBeVisible();
    await expect(page.locator('.tenant-selector-dropdown')).toHaveValue('default');
    const status = await page.evaluate(async () => {
      const response = await fetch('/api/database/stats', {
        credentials: 'include',
        headers: { 'X-Tenant-ID': 'default' },
      });
      return response.status;
    });
    expect(status).toBe(403);
  });
});
