async (page) => {
  const results = [];
  const context = page.context();
  const browser = context.browser();
  const newContext = await browser.newContext({ ignoreHTTPSErrors: true });
  const p = await newContext.newPage();
  
  await p.goto('https://localhost:5173/', { waitUntil: 'networkidle', timeout: 30000 });
  await p.waitForTimeout(3000);
  
  async function clickSidebar(label) {
    const items = await p.$$('.nav-item span');
    for (const item of items) {
      const text = await item.textContent();
      if (text.trim() === label) {
        await item.click();
        await p.waitForTimeout(2000);
        return true;
      }
    }
    return false;
  }
  
  // ===== DEEP DIVE: PROVIDERS =====
  await clickSidebar('Providers');
  await p.waitForTimeout(3000);
  
  const providersDeep = await p.evaluate(() => {
    const body = document.body;
    const text = body.textContent || '';
    const html = body.innerHTML;
    
    // Find all section headings (h2, h3)
    const allHeadings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5')).map(h => ({
      tag: h.tagName,
      text: h.textContent.trim().substring(0, 60),
      classes: h.className.substring(0, 80)
    }));
    
    // Find all elements with "section" or "kind" in class
    const sectionElements = Array.from(document.querySelectorAll('[class*="section"], [class*="kind"], [class*="card-grid"]')).map(e => ({
      tag: e.tagName,
      classes: e.className.substring(0, 120),
      textSample: e.textContent.trim().substring(0, 100)
    })).slice(0, 20);
    
    // Find UUID patterns and show context
    const uuidPattern = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/gi;
    const uuidMatches = [];
    let match;
    const textForSearch = html;
    while ((match = uuidPattern.exec(textForSearch)) !== null) {
      const start = Math.max(0, match.index - 40);
      const end = Math.min(textForSearch.length, match.index + match[0].length + 40);
      uuidMatches.push({
        uuid: match[0],
        context: textForSearch.substring(start, end)
      });
      if (uuidMatches.length >= 5) break;
    }
    
    // Check for legacy notice specifically
    const legacyEl = document.querySelector('[data-testid="legacy-fallback-notice"]');
    
    // Get all elements with data-testid
    const testIds = Array.from(document.querySelectorAll('[data-testid]')).map(e => ({
      testid: e.getAttribute('data-testid'),
      text: e.textContent.trim().substring(0, 80)
    })).slice(0, 20);
    
    // Check if there's a page header specific to providers
    const pageHeader = document.querySelector('.page-header');
    const pageTitle = pageHeader ? pageHeader.textContent.trim() : 'no page-header';
    
    // Look for "Add profile" or similar buttons
    const buttons = Array.from(document.querySelectorAll('button')).map(b => b.textContent.trim().substring(0, 40)).slice(0, 10);
    
    return { allHeadings, sectionElements, uuidMatches, legacyEl: !!legacyEl, testIds, pageTitle, buttons };
  });
  results.push({ page: 'providers-deep', ...providersDeep });
  
  // ===== DEEP DIVE: CONFIGURATION =====
  await clickSidebar('Configuration');
  await p.waitForTimeout(3000);
  
  const configDeep = await p.evaluate(() => {
    const text = document.body.textContent || '';
    
    const allHeadings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5')).map(h => ({
      tag: h.tagName,
      text: h.textContent.trim().substring(0, 60),
    }));
    
    // Get all category sidebar items
    const catSidebar = Array.from(document.querySelectorAll('[class*="category"], [class*="cat-"]')).map(e => ({
      classes: e.className.substring(0, 80),
      text: e.textContent.trim().substring(0, 60)
    })).slice(0, 15);
    
    // All config fields visible
    const configFields = Array.from(document.querySelectorAll('.config-item-card, .config-item, [class*="config-field"]')).map(e => ({
      classes: e.className.substring(0, 80),
      text: e.textContent.trim().substring(0, 80)
    }));
    
    // Look specifically for dim_store and batch_size in text
    const hasDimStoreText = /dim.store|embed_dim_store|Storage embedding dimension/i.test(text);
    const hasBatchSizeText = /batch.size|embed_batch_size|Batch size/i.test(text);
    
    return { allHeadings, catSidebar, configFields, hasDimStoreText, hasBatchSizeText };
  });
  results.push({ page: 'configuration-deep', ...configDeep });
  
  // ===== DEEP DIVE: ADMIN MODELS =====
  await clickSidebar('Model Admin');
  await p.waitForTimeout(3000);
  
  const adminDeep = await p.evaluate(() => {
    const text = document.body.textContent || '';
    
    const allHeadings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5')).map(h => ({
      tag: h.tagName,
      text: h.textContent.trim().substring(0, 80),
    }));
    
    // All sections/cards
    const sections = Array.from(document.querySelectorAll('section, [class*="card"], [class*="group"]')).map(e => ({
      tag: e.tagName,
      classes: e.className.substring(0, 100),
      text: e.textContent.trim().substring(0, 100)
    })).slice(0, 15);
    
    const hasEmbedText = /Embed/i.test(text);
    const hasRerankText = /Rerank/i.test(text);
    const hasDeprecText = /deprecat/i.test(text);
    
    return { allHeadings, sections, textPresence: { hasEmbedText, hasRerankText, hasDeprecText } };
  });
  results.push({ page: 'admin-models-deep', ...adminDeep });
  
  await newContext.close();
  return JSON.stringify(results, null, 2);
}
