async (page) => {
  const context = page.context();
  const browser = context.browser();
  const newContext = await browser.newContext({ ignoreHTTPSErrors: true });
  const p = await newContext.newPage();
  
  await p.goto('https://localhost:5173/', { waitUntil: 'networkidle', timeout: 30000 });
  await p.waitForTimeout(3000);
  
  // Click Configuration
  const items = await p.$$('.nav-item span');
  for (const item of items) {
    const text = await item.textContent();
    if (text.trim() === 'Configuration') {
      await item.click();
      await p.waitForTimeout(2000);
    }
  }
  await p.waitForTimeout(2000);
  
  // Now look for category navigation within ConfigPanel
  const configNav = await p.evaluate(() => {
    // Look for any clickable category items
    const allClickable = Array.from(document.querySelectorAll('[onclick], button, [role="button"], [class*="cat"], .sidebar-config-item, [class*="config-category"]')).map(e => ({
      tag: e.tagName,
      text: e.textContent.trim().substring(0, 60),
      classes: e.className.substring(0, 80),
      role: e.getAttribute('role'),
    }));
    
    // Get ALL text content for searching
    const allText = document.body.textContent || '';
    
    // Check if Provider Selection exists as a config category anywhere
    const psMatch = allText.match(/Provider Selection/i);
    
    // Check for category sidebar specifically
    const catSidebarSelectors = ['.config-categories', '.category-list', '[class*="category-sidebar"]', '.config-sidebar'];
    const catSidebars = [];
    for (const sel of catSidebarSelectors) {
      const els = document.querySelectorAll(sel);
      for (const el of els) {
        catSidebars.push({
          selector: sel,
          items: Array.from(el.children).map(c => ({
            tag: c.tagName,
            text: c.textContent.trim().substring(0, 60),
            classes: c.className.substring(0, 60)
          }))
        });
      }
    }
    
    return { allClickable: allClickable.slice(0, 20), psFound: !!psMatch, catSidebars };
  });
  
  // If we can find a "Provider Selection" text element, try clicking it
  await p.evaluate(() => {
    const allElems = document.querySelectorAll('*');
    for (const el of allElems) {
      if (el.textContent && el.textContent.trim() === 'Provider Selection' && el.children.length === 0) {
        el.click();
        return true;
      }
    }
    // Try partial match
    for (const el of allElems) {
      if (el.textContent && el.textContent.includes('Provider Selection') && el.children.length <= 1) {
        el.click();
        return true;
      }
    }
    return false;
  });
  
  await p.waitForTimeout(2000);
  
  // Now re-check config fields
  const afterClick = await p.evaluate(() => {
    const text = document.body.textContent || '';
    
    const headings = Array.from(document.querySelectorAll('h1, h2, h3')).map(h => ({
      tag: h.tagName,
      text: h.textContent.trim().substring(0, 60)
    }));
    
    // Look for dim_store and batch_size
    const hasDim = /dim.store|embed_dim_store|Storage embedding/i.test(text);
    const hasBatch = /batch.size|Batch size/i.test(text);
    const hasProviderSelection = /Provider Selection/i.test(text);
    
    // Current visible config items
    const configItems = Array.from(document.querySelectorAll('.config-item-card, .config-item')).map(e => ({
      text: e.textContent.trim().substring(0, 80)
    }));
    
    return { headings, configItems, hasDim, hasBatch, hasProviderSelection };
  });
  
  await p.screenshot({ path: '/tmp/playwright-config-final.png', fullPage: true });
  
  await newContext.close();
  return JSON.stringify({ configNav, afterClick }, null, 2);
}
