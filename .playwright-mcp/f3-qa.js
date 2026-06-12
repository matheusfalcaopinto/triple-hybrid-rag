async (page) => {
  const results = [];
  const context = page.context();
  const browser = context.browser();
  const newContext = await browser.newContext({ ignoreHTTPSErrors: true });
  const p = await newContext.newPage();
  
  await p.goto('https://localhost:5173/', { waitUntil: 'networkidle', timeout: 30000 });
  await p.waitForTimeout(3000);
  
  // Helper to click sidebar item by label text
  async function clickSidebar(label) {
    const items = await p.$$('.nav-item span');
    for (const item of items) {
      const text = await item.textContent();
      if (text.trim() === label) {
        await item.click();
        await p.waitForTimeout(1500);
        return true;
      }
    }
    return false;
  }
  
  // ===== PAGE 1: PROVIDERS =====
  await clickSidebar('Providers');
  await p.waitForTimeout(3000);
  
  const providersInfo = await p.evaluate(() => {
    const body = document.body;
    const html = body.innerHTML;
    const text = body.textContent || '';
    
    const h1 = document.querySelector('.page-header h1, h1');
    const heading = h1 ? h1.textContent.trim() : 'no h1';
    
    const kindSections = Array.from(document.querySelectorAll('[data-kind-section]')).map(s => ({
      kind: s.getAttribute('data-kind-section'),
      cardCount: s.querySelectorAll('[class*="card"]').length
    }));
    
    const legacyEl = document.querySelector('[data-testid="legacy-fallback-notice"]');
    const legacyText = legacyEl ? legacyEl.textContent.substring(0, 200) : null;
    
    const uuidPattern = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i;
    const hasUUID = uuidPattern.test(html);
    
    const cards = document.querySelectorAll('[class*="profile-card"], [class*="provider-card"]');
    const cardCount = cards.length;
    
    const textPresence = {
      hasLLM: /LLM/i.test(text),
      hasEmbedding: /Embed/i.test(text),
      hasReranker: /Rerank/i.test(text),
      hasActive: /Active/i.test(text),
      hasReady: /Ready/i.test(text),
      hasLegacy: /legacy|\.env/i.test(text),
      hasCreateProfile: /create|add.*profile/i.test(text),
    };
    
    return { heading, kindSections, legacyText, hasUUID, cardCount, textPresence };
  });
  results.push({ page: 'providers', ...providersInfo });
  await p.screenshot({ path: '/tmp/playwright-providers.png', fullPage: true });
  
  // ===== PAGE 2: CONFIGURATION =====
  await clickSidebar('Configuration');
  await p.waitForTimeout(3000);
  
  const configInfo = await p.evaluate(() => {
    const body = document.body;
    const html = body.innerHTML;
    const text = body.textContent || '';
    
    const h1 = document.querySelector('.page-header h1, h1');
    const heading = h1 ? h1.textContent.trim() : 'no h1';
    
    const psSection = document.querySelector('[data-category="Provider Selection"]');
    const psExists = !!psSection;
    
    const configItems = document.querySelectorAll('[data-testid*="config"], .config-item-card, .config-item');
    const dropdownsInPS = psSection ? psSection.querySelectorAll('select').length : -1;
    
    const categories = Array.from(document.querySelectorAll('[data-category]')).map(c => ({
      dataCategory: c.getAttribute('data-category'),
      fieldCount: c.querySelectorAll('.config-item-card, .config-item, [data-testid*="config"]').length
    }));
    
    const hasUUID = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i.test(html);
    const textPresence = {
      hasProviderSelection: /Provider Selection/i.test(text),
      hasDimStore: /dim.store|embed_dim_store/i.test(text),
      hasBatchSize: /batch.size|embed_batch_size/i.test(text),
    };
    
    return { heading, psExists, configItemCount: configItems.length, dropdownsInPS, categories, hasUUID, textPresence };
  });
  results.push({ page: 'configuration', ...configInfo });
  await p.screenshot({ path: '/tmp/playwright-config.png', fullPage: true });
  
  // ===== PAGE 3: MODEL ADMIN =====
  await clickSidebar('Model Admin');
  await p.waitForTimeout(3000);
  
  const adminInfo = await p.evaluate(() => {
    const body = document.body;
    const html = body.innerHTML;
    const text = body.textContent || '';
    
    const h1 = document.querySelector('.page-header h1, h1');
    const heading = h1 ? h1.textContent.trim() : 'no h1';
    
    const headings = Array.from(document.querySelectorAll('h2, h3, h4')).map(h => h.textContent.trim()).filter(Boolean);
    
    const banners = document.querySelectorAll('[data-testid="deprecation-banner"], [class*="deprecat"], [class*="banner"]');
    const bannerTexts = Array.from(banners).map(b => b.textContent.trim().substring(0, 100));
    
    const hasUUID = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i.test(html);
    const textPresence = {
      hasLLM: /LLM/i.test(text),
      hasEmbedding: /Embed/i.test(text),
      hasReranker: /Rerank/i.test(text),
      hasDeprecation: /deprecat/i.test(text),
    };
    
    return { heading, groupHeadings: headings, banners: bannerTexts, hasUUID, textPresence };
  });
  results.push({ page: 'admin-models', ...adminInfo });
  await p.screenshot({ path: '/tmp/playwright-admin-models.png', fullPage: true });
  
  await newContext.close();
  return JSON.stringify(results, null, 2);
}
