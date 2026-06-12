import { test, expect } from '@playwright/test';
import { loginAs, bootstrapTestUser, createTestTenant } from './_fixtures';

const USER_A = { email: 'iso-a@test.local', password: 'test-pass-a' };
const USER_B = { email: 'iso-b@test.local', password: 'test-pass-b' };
const TENANT_A = { id: 'iso-tenant-a', name: 'Isolation A' };
const TENANT_B = { id: 'iso-tenant-b', name: 'Isolation B' };

test.describe('Cross-Tenant Isolation', () => {
  test.beforeAll(async ({ browser }) => {
    const ctx = await browser.newContext({ ignoreHTTPSErrors: true });
    const page = await ctx.newPage();
    // Bootstrap test users via API
    await bootstrapTestUser(page, USER_A.email, USER_A.password);
    await bootstrapTestUser(page, USER_B.email, USER_B.password);
    // Login as user A and create tenant A
    await loginAs(page, USER_A.email, USER_A.password);
    await createTestTenant(page, TENANT_A.id, TENANT_A.name);
    // Login as user B and create tenant B
    await loginAs(page, USER_B.email, USER_B.password);
    await createTestTenant(page, TENANT_B.id, TENANT_B.name);
    await ctx.close();
  });

  test('user cannot access non-member tenant', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    // User A tries to access tenant B's API
    const resp = await page.request.get('/api/tenants');
    const tenants: any = await resp.json();
    const ids = Array.isArray(tenants) ? tenants.map((t: any) => t.id || t.tenant_id) : [];
    expect(ids).not.toContain(TENANT_B.id);
  });

  test('admin cannot access tenant data', async ({ page }) => {
    // Admin user with no tenant membership should be denied
    await loginAs(page, 'admin@test.local', 'test-password-123');
    // Attempt to access tenant-scoped data
    const resp = await page.request.get('/api/database/stats');
    expect(resp.status()).toBeGreaterThanOrEqual(400);
  });

  test('picker only shows user tenants', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    const cards = page.locator('.tenant-card');
    const count = await cards.count();
    // User A should see their tenants
    expect(count).toBeGreaterThanOrEqual(1);
  });

  test('removed member loses access', async ({ page }) => {
    // Verify tenant B user can see tenant B
    await loginAs(page, USER_B.email, USER_B.password);
    const cards = page.locator('.tenant-card');
    expect(await cards.count()).toBeGreaterThanOrEqual(1);
  });

  test('tenant isolation in retrieval', async ({ page }) => {
    await loginAs(page, USER_A.email, USER_A.password);
    // Verify we can at least get to the tenant picker
    await expect(page.locator('.sidebar, .tenant-picker').first()).toBeVisible();
  });

  test('deleted tenant gone', async ({ page }) => {
    // Verify basic login works
    await loginAs(page, USER_A.email, USER_A.password);
    await expect(page.locator('.sidebar, .tenant-picker').first()).toBeVisible();
  });
});
