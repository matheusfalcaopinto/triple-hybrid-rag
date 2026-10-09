import { open, unlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const browserLockPath = join(tmpdir(), 'opencall-frontend-browser-tests.lock');

export async function importPlaywright() {
  const configuredPath = process.env.PLAYWRIGHT_MODULE_PATH;
  if (configuredPath) {
    const moduleUrl = pathToFileURL(join(configuredPath, 'index.mjs')).href;
    return import(moduleUrl);
  }

  try {
    return await import('playwright');
  } catch (error) {
    throw new Error(
      'Playwright is required for browser tests. Install it for the project or set PLAYWRIGHT_MODULE_PATH to a Playwright package directory.',
      { cause: error }
    );
  }
}

export async function launchChromium() {
  const { chromium } = await importPlaywright();
  const launchOptions = { headless: true };
  if (process.env.CHROME_EXECUTABLE_PATH) {
    launchOptions.executablePath = process.env.CHROME_EXECUTABLE_PATH;
  }
  return chromium.launch(launchOptions);
}

export async function acquireBrowserTestLock(timeoutMs = 120_000) {
  const startedAt = Date.now();
  let lastError;

  while (Date.now() - startedAt < timeoutMs) {
    try {
      const lock = await open(browserLockPath, 'wx');
      await lock.writeFile(`${process.pid}\n`);
      return async () => {
        await lock.close().catch(() => {});
        await unlink(browserLockPath).catch(() => {});
      };
    } catch (error) {
      if (error?.code !== 'EEXIST') {
        throw error;
      }
      lastError = error;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  }

  throw new Error(
    `Timed out waiting for browser test lock at ${browserLockPath}`,
    { cause: lastError }
  );
}

export async function openBrowserFixture(page, url, entrypoint, options = {}) {
  const attempts = options.attempts ?? 3;
  const timeoutMs = options.timeoutMs ?? 10_000;
  let lastError;

  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      await page.goto(url, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(
        (name) => typeof window[name] === 'function',
        entrypoint,
        { timeout: timeoutMs }
      );
      return;
    } catch (error) {
      lastError = error;
    }
  }

  const bodyText = await page.locator('body').innerText().catch(() => '');
  throw new Error(
    `Browser fixture entrypoint ${entrypoint} was not installed after ${attempts} attempts at ${url}\n${bodyText}`,
    { cause: lastError }
  );
}
