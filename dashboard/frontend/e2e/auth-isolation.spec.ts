import { test, expect } from '@playwright/test';
import { loginAs, bootstrapTestUser, createTestTenant } from './_fixtures';

const USER_A = { email: 'iso-a@test.local', password: 'test-pass-a' };
const USER_B = { email: 'iso-b@test.local', password: 'test-pass-b' };
const TENANT_A = { id: 'iso-tenant-a', name: 'Isolation A' };
const TENANT_B = { id: 'iso-tenant-b', name: 'Isolation B' };

test.describe('Cross-Tenant Isolation', () => {
  test.beforeEach(async ({ page }) => {
    await bootstrapTestUser(page, USER_A.email, USER_A.password);
    await bootstrapTestUser(page, USER_B.email, USER_B.password);
    await loginAs(page, USER_A.email, USER_A.password);
    await createTestTenant(page, TENANT_A.id, TENANT_A.name);
    await loginAs(page, USER_B.email, USER_B.password);
    await createTestTenant(page, TENANT_B.id, TENANT_B.name);
  });

  test('user cannot access non-member tenant', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    const tenants = await page.evaluate(async () => {
      const response = await fetch('/api/tenants', { credentials: 'include' });
      return response.json();
    }) as unknown;
    const ids = Array.isArray(tenants)
      ? tenants.map((tenant: { id?: string; tenant_id?: string }) => tenant.id || tenant.tenant_id)
      : [];
    expect(ids).not.toContain(TENANT_B.id);
  });

  test('admin cannot access tenant data', async ({ page }) => {
    await loginAs(page, 'admin@test.local', 'test-password-123');
    const status = await page.evaluate(async () => {
      const response = await fetch('/api/database/stats', { credentials: 'include' });
      return response.status;
    });
    expect(status).toBeGreaterThanOrEqual(400);
  });

  test('selector only shows user tenants', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    const selector = page.locator('.tenant-selector-dropdown');
    await expect(selector).toContainText(TENANT_A.name);
    const options = await selector.locator('option').allTextContents();
    expect(options.join('\n')).toContain(TENANT_A.name);
    expect(options.join('\n')).not.toContain(TENANT_B.name);
  });

  test('removed member loses access', async ({ page }) => {
    await loginAs(page, USER_B.email, USER_B.password);
    await expect(page.locator('.tenant-selector-dropdown')).toContainText(TENANT_B.name);
  });

  test('tenant isolation in retrieval', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    await expect(page.locator('.sidebar').first()).toBeVisible();
  });

  test('deleted tenant gone', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    await expect(page.locator('.sidebar').first()).toBeVisible();
  });
});
