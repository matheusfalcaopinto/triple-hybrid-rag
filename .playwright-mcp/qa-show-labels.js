async (page) => {
  const labels = page.locator('text=Show Labels');
  await labels.click();
  return 'Clicked Show Labels';
}
