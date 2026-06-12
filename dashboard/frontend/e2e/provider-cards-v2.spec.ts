import { test, expect } from '@playwright/test';

/**
 * Provider Cards v2 — Comprehensive E2E test for the complete user flow.
 *
 * Exercises:
 *   1. Navigate to Providers page
 *   2. Verify 3 kind sections render (llm, embedding, reranker — all visible)
 *   3. Create a profile via modal for each kind (LLM, Embedding, Reranker)
 *   4. Verify cards appear in correct sections with kind-specific params
 *   5. Run readiness check on each profile, verify badge updates
 *   6. Force-activate LLM profile via API → reload → verify active indicator
 *   7. Verify active card has .profile-card.active class and "Active" badge
 *   8. Navigate to ConfigPanel → Provider Selection → verify exactly 2 fields
 *   9. Navigate to AdminModelSetup → verify only LLM model group visible
 *  10. Verify no UUID patterns visible in profile card text content
 *
 * REQUIRES: Backend on port 8009 (dashboard backend + Vite proxy).
 * Self-contained: creates profiles via UI, cleans up via API.
 * Activation is tested via direct API call (POST /v1/llm-profiles/{id}/activate)
 * to bypass the readiness gate when using placeholder API keys.
 */

const LLM_PROFILE_NAME = 'E2E Test LLM v2';
const EMBED_PROFILE_NAME = 'E2E Test Embedding v2';
const RERANK_PROFILE_NAME = 'E2E Test Reranker v2';
const PLACEHOLDER_API_KEY = 'test-api-key-v2-placeholder';

const UUID_PATTERN = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i;

test.describe('Provider Cards v2', () => {
    test.describe.configure({ mode: 'serial' });

    /** Delete any profiles created during the test, even on failure. */
    test.afterEach(async ({ page }) => {
        for (const profileName of [LLM_PROFILE_NAME, EMBED_PROFILE_NAME, RERANK_PROFILE_NAME]) {
            try {
                const resp = await page.request.get('/v1/llm-profiles');
                if (!resp.ok()) continue;
                const data = await resp.json();
                const profile = data.profiles?.find(
                    (p: { display_name: string }) => p.display_name === profileName,
                );
                if (profile?.id) {
                    await page.request.delete(`/v1/llm-profiles/${encodeURIComponent(profile.id)}`);
                }
            } catch {
                // best-effort cleanup — ignore any errors
            }
        }
    });

    test('full card → create → readiness → activate → cross-page verify → no UUIDs', async ({
        page,
    }) => {
        // ═══════════════════════════════════════════════════════════════════════
        // Step 1: Navigate to Providers page
        // ═══════════════════════════════════════════════════════════════════════
        await page.goto('/');
        await page.locator('nav.sidebar-nav').getByText('Providers', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Provider Profiles');
        await page.screenshot({ path: '.omo/evidence/task-11-step-1-navigate.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 2: Verify 3 kind sections render simultaneously (v2 stacked layout)
        // ═══════════════════════════════════════════════════════════════════════
        await expect(page.locator('h3').filter({ hasText: 'Llm' })).toBeVisible({
            timeout: 10_000,
        });
        await expect(page.locator('h3').filter({ hasText: 'Embedding' })).toBeVisible();
        await expect(page.locator('h3').filter({ hasText: 'Reranker' })).toBeVisible();
        await page.screenshot({ path: '.omo/evidence/task-11-step-2-sections.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 3a: Create LLM profile via legacy CTA button
        // ═══════════════════════════════════════════════════════════════════════
        // Legacy fallback notice appears when all 3 kinds have zero profiles
        const legacyNotice = page.locator('[data-testid="legacy-fallback-notice"]');
        await expect(legacyNotice).toBeVisible({ timeout: 10_000 });
        await expect(page.locator('[data-testid="legacy-cta-llm"]')).toBeVisible();
        await expect(page.locator('[data-testid="legacy-cta-embedding"]')).toBeVisible();
        await expect(page.locator('[data-testid="legacy-cta-reranker"]')).toBeVisible();

        await page.locator('[data-testid="legacy-cta-llm"]').click();
        await expect(page.locator('.modal')).toBeVisible({ timeout: 5_000 });

        // Fill LLM form (only basic fields — no kind-specific extras for LLM)
        await page.locator('.modal input[placeholder="My Profile"]').fill(LLM_PROFILE_NAME);
        await page.locator('.modal input[placeholder="https://api.example.com/v1"]').fill('https://api.openai.com/v1');
        await page.locator('.modal input[placeholder="model-name"]').fill('gpt-4o-mini');
        await page.locator('.modal input[placeholder="Enter API key"]').fill(PLACEHOLDER_API_KEY);
        await page.screenshot({ path: '.omo/evidence/task-11-step-3a-llm-form.png' });

        await page.getByRole('button', { name: 'Create Profile' }).click();
        // Modal should close; LLM profile card should appear
        await expect(page.locator('.profile-card').filter({ hasText: LLM_PROFILE_NAME })).toBeVisible({
            timeout: 10_000,
        });
        await page.screenshot({ path: '.omo/evidence/task-11-step-3a-llm-card.png' });

        // Capture LLM profile ID via API for later activation
        let llmProfileId = '';
        {
            const resp = await page.request.get('/v1/llm-profiles?kind=llm');
            const data = await resp.json();
            const profile = data.profiles?.find(
                (p: { display_name: string }) => p.display_name === LLM_PROFILE_NAME,
            );
            llmProfileId = profile?.id ?? '';
            expect(llmProfileId).toBeTruthy();
        }

        // ═══════════════════════════════════════════════════════════════════════
        // Step 3b: Create Embedding profile
        // (Legacy fallback disappeared → use section empty-state button)
        // ═══════════════════════════════════════════════════════════════════════
        await page.getByRole('button', { name: 'Create Embedding Profile' }).click();
        await expect(page.locator('.modal')).toBeVisible({ timeout: 5_000 });

        // Embedding form: basic fields + dimensions, task_query, task_passage
        await page.locator('.modal input[placeholder="My Profile"]').fill(EMBED_PROFILE_NAME);
        await page.locator('.modal input[placeholder="https://api.example.com/v1"]').fill('https://api.openai.com/v1');
        await page.locator('.modal input[placeholder="model-name"]').fill('text-embedding-3-small');
        await page.locator('.modal input[placeholder="Enter API key"]').fill(PLACEHOLDER_API_KEY);
        // Dimensions (number input, placeholder="1024")
        await page.locator('.modal input[placeholder="1024"]').fill('768');
        // Task query/passage (optional)
        await page.locator('.modal input[placeholder="retrieval.query"]').fill('retrieval.query');
        await page.locator('.modal input[placeholder="retrieval.passage"]').fill('retrieval.passage');
        await page.screenshot({ path: '.omo/evidence/task-11-step-3b-embed-form.png' });

        await page.getByRole('button', { name: 'Create Profile' }).click();
        await expect(page.locator('.profile-card').filter({ hasText: EMBED_PROFILE_NAME })).toBeVisible({
            timeout: 10_000,
        });
        // Verify embedding-specific params visible on card
        const embedCard = page.locator('.profile-card').filter({ hasText: EMBED_PROFILE_NAME });
        await expect(embedCard.locator('code').filter({ hasText: '768d' })).toBeVisible(); // Dimensions
        await page.screenshot({ path: '.omo/evidence/task-11-step-3b-embed-card.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 3c: Create Reranker profile
        // ═══════════════════════════════════════════════════════════════════════
        await page.getByRole('button', { name: 'Create Reranker Profile' }).click();
        await expect(page.locator('.modal')).toBeVisible({ timeout: 5_000 });

        // Reranker form: basic fields + top_n
        await page.locator('.modal input[placeholder="My Profile"]').fill(RERANK_PROFILE_NAME);
        await page.locator('.modal input[placeholder="https://api.example.com/v1"]').fill('https://api.openai.com/v1');
        await page.locator('.modal input[placeholder="model-name"]').fill('jina-reranker-v3');
        await page.locator('.modal input[placeholder="Enter API key"]').fill(PLACEHOLDER_API_KEY);
        // Top N (number input, placeholder="10")
        await page.locator('.modal input[placeholder="10"]').fill('5');
        await page.screenshot({ path: '.omo/evidence/task-11-step-3c-reranker-form.png' });

        await page.getByRole('button', { name: 'Create Profile' }).click();
        await expect(page.locator('.profile-card').filter({ hasText: RERANK_PROFILE_NAME })).toBeVisible({
            timeout: 10_000,
        });
        // Verify reranker-specific params visible on card
        const rerankerCard = page.locator('.profile-card').filter({ hasText: RERANK_PROFILE_NAME });
        await expect(rerankerCard.locator('code').filter({ hasText: '5' })).toBeVisible(); // Top N
        await page.screenshot({ path: '.omo/evidence/task-11-step-3c-reranker-card.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 4: Verify all 3 sections now show profile count > 0
        // ═══════════════════════════════════════════════════════════════════════
        await expect(page.locator('h3').filter({ hasText: 'Llm' }).locator('span')).toContainText('(1)');
        await expect(page.locator('h3').filter({ hasText: 'Embedding' }).locator('span')).toContainText('(1)');
        await expect(page.locator('h3').filter({ hasText: 'Reranker' }).locator('span')).toContainText('(1)');
        await page.screenshot({ path: '.omo/evidence/task-11-step-4-all-cards.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 5: Run readiness check on all 3 profiles
        // ═══════════════════════════════════════════════════════════════════════
        // LLM readiness
        const llmCard = page.locator('.profile-card').filter({ hasText: LLM_PROFILE_NAME });
        await llmCard.getByRole('button', { name: 'Check readiness' }).click();
        // Wait for badge update (any status — placeholder keys may fail gracefully)
        await expect(llmCard.locator('.badge-error, .badge-success, .badge-warning')).toBeVisible({
            timeout: 20_000,
        });
        await page.screenshot({ path: '.omo/evidence/task-11-step-5a-llm-readiness.png' });

        // Embedding readiness
        const embedCard2 = page.locator('.profile-card').filter({ hasText: EMBED_PROFILE_NAME });
        await embedCard2.getByRole('button', { name: 'Check readiness' }).click();
        await expect(embedCard2.locator('.badge-error, .badge-success, .badge-warning')).toBeVisible({
            timeout: 20_000,
        });
        await page.screenshot({ path: '.omo/evidence/task-11-step-5b-embed-readiness.png' });

        // Reranker readiness
        const rerankerCard2 = page.locator('.profile-card').filter({ hasText: RERANK_PROFILE_NAME });
        await rerankerCard2.getByRole('button', { name: 'Check readiness' }).click();
        await expect(rerankerCard2.locator('.badge-error, .badge-success, .badge-warning')).toBeVisible({
            timeout: 20_000,
        });
        await page.screenshot({ path: '.omo/evidence/task-11-step-5c-reranker-readiness.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 6: Force-activate the LLM profile via API (bypass readiness gate)
        // ═══════════════════════════════════════════════════════════════════════
        const activateResp = await page.request.post(
            `/v1/llm-profiles/${encodeURIComponent(llmProfileId)}/activate`,
        );
        expect(activateResp.ok()).toBeTruthy();

        // Verify via API: LLM profile is_active === true
        {
            const resp = await page.request.get('/v1/llm-profiles?kind=llm');
            const data = await resp.json();
            const profile = data.profiles?.find(
                (p: { display_name: string }) => p.display_name === LLM_PROFILE_NAME,
            );
            expect(profile?.is_active).toBe(true);
        }

        // ═══════════════════════════════════════════════════════════════════════
        // Step 7: Reload Providers page → verify active indicator in UI
        // ═══════════════════════════════════════════════════════════════════════
        await page.locator('nav.sidebar-nav').getByText('Providers', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Provider Profiles');

        // Active card should have .profile-card.active class and "Active" badge
        const activeCard = page.locator('.profile-card.active').filter({ hasText: LLM_PROFILE_NAME });
        await expect(activeCard).toBeVisible({ timeout: 10_000 });
        await expect(activeCard.locator('.badge-purple').filter({ hasText: 'Active' })).toBeVisible();
        await page.screenshot({ path: '.omo/evidence/task-11-step-7-active-indicator.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 8: Navigate to Configuration → Provider Selection → verify 2 fields
        // ═══════════════════════════════════════════════════════════════════════
        await page.locator('nav.sidebar-nav').getByText('Configuration', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Configuration');

        // Click "Provider Selection" category in sidebar
        await page.locator('.config-sidebar-item').filter({ hasText: 'Provider Selection' }).click();
        await page.screenshot({ path: '.omo/evidence/task-11-step-8a-config-provider-selection.png' });

        // Verify exactly 2 config fields are visible in Provider Selection category
        // After Tasks 6-10 cleanup: only rag_llm_provider + one other remain (was 10)
        const configSelects = page.locator('[data-testid^="config-select-"]');
        const selectCount = await configSelects.count();
        expect(selectCount).toBe(2);
        await page.screenshot({ path: '.omo/evidence/task-11-step-8b-two-fields.png' });

        // Verify both fields are visible
        for (let i = 0; i < selectCount; i++) {
            await expect(configSelects.nth(i)).toBeVisible();
        }

        // ═══════════════════════════════════════════════════════════════════════
        // Step 9: Navigate to AdminModelSetup → verify only LLM model group
        // ═══════════════════════════════════════════════════════════════════════
        await page.locator('nav.sidebar-nav').getByText('Model Admin', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Admin Model Setup');

        // Wait for sidebar model groups to load
        const modelGroupItems = page.locator('.config-sidebar-item');
        await expect(modelGroupItems.first()).toBeVisible({ timeout: 10_000 });

        // Verify only 1 model group (LLM) — embedding and reranker groups removed
        const groupCount = await modelGroupItems.count();
        expect(groupCount).toBe(1);

        // Verify the single group is an LLM model group (not embedding/reranker)
        const groupLabel = await modelGroupItems.first().locator('.config-sidebar-item-label').innerText();
        expect(groupLabel.toLowerCase()).toContain('llm');

        // Verify no Embedding or Reranker model groups exist in the sidebar
        const sidebarText = await page.locator('.config-sidebar-nav').innerText();
        expect(sidebarText).not.toMatch(/embedding/i);
        expect(sidebarText).not.toMatch(/reranker/i);
        await page.screenshot({ path: '.omo/evidence/task-11-step-9-llm-only-group.png' });

        // ═══════════════════════════════════════════════════════════════════════
        // Step 10: Verify no UUIDs visible in profile cards
        // ═══════════════════════════════════════════════════════════════════════
        // Navigate back to Providers to check all cards
        await page.locator('nav.sidebar-nav').getByText('Providers', { exact: true }).click();
        await expect(page.locator('h2')).toContainText('Provider Profiles');
        await expect(page.locator('.profile-card').first()).toBeVisible({ timeout: 10_000 });

        // Verify no profile card renders a UUID as visible text
        const profileCards = page.locator('.profile-card');
        const cardCount = await profileCards.count();
        expect(cardCount).toBeGreaterThanOrEqual(3);

        for (let i = 0; i < cardCount; i++) {
            const cardText = await profileCards.nth(i).innerText();
            expect(cardText).not.toMatch(UUID_PATTERN);
        }

        // Also verify the legacy fallback notice does not leak UUIDs
        const legacyNoticeVisible = await legacyNotice.isVisible().catch(() => false);
        if (legacyNoticeVisible) {
            const legacyText = await legacyNotice.innerText();
            expect(legacyText).not.toMatch(UUID_PATTERN);
        }

        // Verify the modal (if open) does not show UUIDs
        const modalVisible = await page.locator('.modal').isVisible().catch(() => false);
        if (modalVisible) {
            const modalText = await page.locator('.modal').innerText();
            expect(modalText).not.toMatch(UUID_PATTERN);
        }

        await page.screenshot({ path: '.omo/evidence/task-11-step-10-no-uuids.png' });
    });
});
