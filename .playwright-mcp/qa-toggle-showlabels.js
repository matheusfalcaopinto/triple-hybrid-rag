async (page) => {
  const els = page.locator('.graph-drawer-toggle');
  const count = await els.count();
  if (count > 0) {
    await els.nth(1).click();
    return 'Clicked toggle ' + (1);
  }
  return 'No toggles found: ' + count;
}
