import { test, expect } from '@playwright/test';
import { loginAs } from './_fixtures';

const CREDS = { email: 'test@example.com', password: 'test-password-123' };

test.describe('Tenant Switch', () => {
  test('picker shows only the logged-in user memberships', async ({ page }) => {
    await loginAs(page, CREDS.email, CREDS.password);

    await expect(page.locator('.tenant-selector-dropdown')).toBeVisible();
    const options = await page.locator('.tenant-selector-dropdown option').allTextContents();
    expect(options.join('\n')).toContain('Default Tenant');
    expect(options.join('\n')).toContain('Tenant A Research');
    expect(options.join('\n')).not.toContain('Isolation B');
  });

  test('selecting a tenant persists the active tenant in the dashboard session', async ({ page }) => {
    await loginAs(page, CREDS.email, CREDS.password);
    await expect(page.locator('.sidebar')).toBeVisible();

    await page.locator('.tenant-selector-dropdown').selectOption('tenant-a');
    await expect(page.locator('.tenant-selector-dropdown')).toHaveValue('tenant-a');

    const sessionTenant = await page.evaluate(async () => {
      const response = await fetch('/api/session/current', { credentials: 'include' });
      const body = await response.json();
      return body.session.state.current_tenant;
    });
    expect(sessionTenant).toBe('tenant-a');
  });

  test('switching tenant keeps the workspace mounted', async ({ page }) => {
    await loginAs(page, CREDS.email, CREDS.password);
    await page.locator('.tenant-selector-dropdown').selectOption('tenant-a');

    await expect(page.locator('.sidebar')).toBeVisible();
    await expect(page.locator('.tenant-selector-dropdown')).toHaveValue('tenant-a');
  });

  test('no memberships shows fallback selector without authorizing tenant data', async ({ page }) => {
    await loginAs(page, 'admin@test.local', 'test-password-123');

    await expect(page.locator('.sidebar')).toBeVisible();
    await expect(page.locator('.tenant-selector-dropdown')).toHaveValue('default');
    const tenantIds = await page.evaluate(async () => {
      const response = await fetch('/api/tenants', { credentials: 'include' });
      const tenants = await response.json();
      return Array.isArray(tenants) ? tenants.map((tenant) => tenant.id) : [];
    });
    expect(tenantIds).toEqual([]);
  });
});
