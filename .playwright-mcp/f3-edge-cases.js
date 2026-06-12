async (page) => {
  const results = {};
  const context = page.context();
  const browser = context.browser();
  const newContext = await browser.newContext({ ignoreHTTPSErrors: true });
  const p = await newContext.newPage();
  
  await p.goto('https://localhost:5173/', { waitUntil: 'networkidle', timeout: 30000 });
  await p.waitForTimeout(3000);
  
  // Helper
  async function clickSidebar(label) {
    const items = await p.$$('.nav-item span');
    for (const item of items) {
      if ((await item.textContent()).trim() === label) {
        await item.click();
        await p.waitForTimeout(1500);
        return true;
      }
    }
    return false;
  }
  
  // ===== EDGE CASE 1: Empty state verification =====
  await clickSidebar('Providers');
  await p.waitForTimeout(2000);
  
  const emptyState = await p.evaluate(() => {
    const text = document.body.textContent || '';
    const html = document.body.innerHTML;
    
    // Check that embedding(0) section exists
    const embHeading = Array.from(document.querySelectorAll('h3')).find(h => /Embedding.*0/.test(h.textContent));
    const rerankHeading = Array.from(document.querySelectorAll('h3')).find(h => /Reranker.*0/.test(h.textContent));
    
    // Check for empty state text/indicators
    const hasNoProfiles = /no.*profile|empty|create.*first/i.test(text);
    const hasCreateButton = /create.*embedding.*profile|create.*reranker.*profile/i.test(text);
    
    // Check for legacy notice specifically
    const legacyEl = document.querySelector('[data-testid="legacy-fallback-notice"]');
    const hasLegacyNotice = !!legacyEl;
    
    return { 
      hasEmbHeading: !!embHeading, 
      hasRerankHeading: !!rerankHeading,
      embText: embHeading ? embHeading.textContent.trim() : null,
      rerankText: rerankHeading ? rerankHeading.textContent.trim() : null,
      hasNoProfiles,
      hasCreateButton,
      hasLegacyNotice
    };
  });
  results.emptyState = emptyState;
  
  // ===== EDGE CASE 2: Rapid clicks between pages =====
  const rapidClickResults = [];
  for (let i = 0; i < 5; i++) {
    await clickSidebar('Configuration');
    await p.waitForTimeout(300);
    await clickSidebar('Model Admin');
    await p.waitForTimeout(300);
    await clickSidebar('Providers');
    await p.waitForTimeout(300);
  }
  
  // After rapid clicks, check page is stable
  const postRapid = await p.evaluate(() => {
    const h2 = document.querySelector('h2');
    const h3s = Array.from(document.querySelectorAll('h3')).map(h => h.textContent.trim());
    const errors = Array.from(document.querySelectorAll('[class*="error"], [class*="crash"]')).map(e => e.textContent.trim().substring(0, 50));
    return { h2Text: h2 ? h2.textContent.trim() : 'no h2', h3s, errors };
  });
  results.rapidClicks = { stable: true, postRapid };
  
  // ===== EDGE CASE 3: Network failure simulation (offline mode) =====
  // Simulate going offline then back online
  await p.route('**/v1/**', route => route.abort('connectionrefused'));
  await clickSidebar('Configuration');
  await p.waitForTimeout(2000);
  
  const offlineState = await p.evaluate(() => {
    const text = document.body.textContent || '';
    const hasError = /error|unavailable|failed|retry/i.test(text);
    const stillRenders = document.querySelectorAll('.config-sidebar-item').length > 0;
    return { hasError, stillRenders };
  });
  results.offlineState = offlineState;
  
  // Unroute and verify recovery
  await p.unroute('**/v1/**');
  await p.waitForTimeout(1000);
  await clickSidebar('Dashboard');
  await p.waitForTimeout(1000);
  await clickSidebar('Providers');
  await p.waitForTimeout(2000);
  
  const recoveryState = await p.evaluate(() => {
    const hasHeadings = document.querySelectorAll('h3').length > 0;
    return { recovered: hasHeadings };
  });
  results.recovery = recoveryState;
  
  await newContext.close();
  return JSON.stringify(results, null, 2);
}
