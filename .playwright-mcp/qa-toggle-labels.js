async (page) => {
  const summaries = await page.locator('summary').all();
  for (const s of summaries) {
    const txt = await s.textContent();
    if (txt.trim() === 'Nodes') {
      const details = await s.evaluate(el => el.closest('details'));
      if (details) {
        const checkboxes = details.querySelectorAll('input[type="checkbox"]');
        if (checkboxes.length > 0) {
          checkboxes[checkboxes.length - 1].click();
          return 'Toggled Show Labels';
        }
      }
    }
  }
  return 'Not found';
}
