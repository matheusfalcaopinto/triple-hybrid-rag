import { test, expect } from '@playwright/test';
import { loginAs } from './_fixtures';

const CREDS = { email: 'admin@test.local', password: 'test-password-123' };

test.describe('Auth Login', () => {
  test('valid credentials shows tenant picker', async ({ page }) => {
    await loginAs(page, CREDS.email, CREDS.password);
    await expect(page.locator('.sidebar, .tenant-picker').first()).toBeVisible();
  });
  test('invalid password shows error', async ({ page }) => {
    await loginAs(page, CREDS.email, 'wrong-password');
    await expect(page.locator('.error-message')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('.login-form')).toBeVisible();
  });
  test('nonexistent email shows same error', async ({ page }) => {
    await loginAs(page, 'noone@test.local', 'anything');
    await expect(page.locator('.error-message')).toBeVisible({ timeout: 10000 });
  });
  test('logout returns to login page', async ({ page }) => {
    await loginAs(page, CREDS.email, CREDS.password);
    await page.locator('text=Logout').first().click();
    await expect(page.locator('.login-form')).toBeVisible();
  });
  test('session persists across reload', async ({ page }) => {
    await loginAs(page, CREDS.email, CREDS.password);
    await page.reload();
    await expect(page.locator('.sidebar, .tenant-picker').first()).toBeVisible();
  });
});
