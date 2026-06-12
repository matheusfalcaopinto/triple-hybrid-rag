async (page) => {
  const ranges = page.locator('input[type="range"]');
  const inputs = page.locator('input[type="number"]');
  for (let i = 0; i < 5; i++) {
    await ranges.nth(4).fill('0.5');
    await ranges.nth(4).fill('5.0');
  }
  await ranges.nth(4).fill('3.0');
  const finalVal = await inputs.nth(4).inputValue();
  return 'Final linkWidth=' + finalVal;
}
