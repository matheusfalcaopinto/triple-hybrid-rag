import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

test('operator queue and campaign list recover remote state without reload', async () => {
  const releaseBrowserLock = await acquireBrowserTestLock();
  let fixtureServer;
  let browser;

  try {
    fixtureServer = await startFixtureServer();
    browser = await launchChromium();
    const page = await browser.newPage();
    const consoleMessages = [];
    const failedRequests = [];
    page.on('console', (message) => {
      consoleMessages.push(`${message.type()}: ${message.text()}`);
    });
    page.on('requestfailed', (request) => {
      failedRequests.push(`${request.method()} ${request.url()} ${request.failure()?.errorText}`);
    });
    page.on('pageerror', (error) => {
      throw error;
    });

    await page.goto(fixtureServer.url);
    await page.waitForFunction(
      () => typeof window.runOperatorStateRegressionTest === 'function',
      { timeout: 30_000 },
    ).catch(async (error) => {
      throw new Error(
        [
          error.message,
          `url=${page.url()}`,
          `body=${await page.locator('body').innerText().catch(() => '<unavailable>')}`,
          `console=${consoleMessages.join('\n')}`,
          `failed=${failedRequests.join('\n')}`,
        ].join('\n'),
      );
    });
    const result = await page.evaluate(() => window.runOperatorStateRegressionTest());

    assert.deepEqual(result.remoteArrival, {
      queueRequests: ['est-a', 'est-a'],
      hasRemote: true,
    });
    assert.equal(result.claimRemoval.sessionPosts, 1);
    assert.equal(result.claimRemoval.claimPosts, 1);
    assert.ok(result.claimRemoval.queueRequests.length >= 2);
    assert.ok(result.claimRemoval.queueRequests.every((id) => id === 'est-a'));
    assert.deepEqual(result.expiryRemoval, {
      queueRequests: ['est-a', 'est-a'],
      removed: true,
    });
    assert.equal(result.transientRecovery.recovered, true);
    assert.deepEqual(result.transientRecovery.queueRequests, ['est-a', 'est-a']);
    assert.deepEqual(result.permanentQueueStop, {
      queueRequests: ['est-a'],
      requestsAtError: 1,
      requestsAfterRefetchWindow: 1,
      visibleError: true,
    });
    assert.deepEqual([...new Set(result.tenantSwitchUnmount.queueRequests)], ['est-a', 'est-b']);
    assert.equal(
      result.tenantSwitchUnmount.requestsAfterUnmount,
      result.tenantSwitchUnmount.requestsAtUnmount,
    );
    assert.deepEqual(result.campaignReadback, {
      campaignListRequests: 3,
      campaignPausePosts: 1,
      campaignResumePosts: 1,
      status: 'running',
    });
  } finally {
    await browser?.close();
    await fixtureServer?.close();
    await releaseBrowserLock();
  }
});

async function startFixtureServer() {
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-operator-state-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: false,
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
    logLevel: 'error',
    cacheDir: join(tempDir, '.vite-operator-state-cache'),
  });

  const server = createServer(async (request, response) => {
    try {
      if (request.url?.startsWith('/__operator_state_test.html')) {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__operator_state_test.html',
          `
          <!doctype html>
          <html>
            <head><title>operator state browser regression</title></head>
            <body>
              <div id="root"></div>
              <script type="module" src="/tests/operatorState.browser.fixture.tsx"></script>
            </body>
          </html>
        `,
        );
        response.writeHead(200, { 'Content-Type': 'text/html' });
        response.end(html);
        return;
      }
      vite.middlewares(request, response, () => {
        response.statusCode = 404;
        response.end('Not found');
      });
    } catch (error) {
      response.statusCode = 500;
      response.end(error instanceof Error ? error.stack : String(error));
    }
  });

  await new Promise((resolveListen) => server.listen(0, '127.0.0.1', resolveListen));
  const address = server.address();
  assert(address && typeof address === 'object');

  return {
    url: `http://127.0.0.1:${address.port}/__operator_state_test.html`,
    close: async () => {
      await new Promise((resolveClose) => server.close(resolveClose));
      await vite.close();
      await rm(tempDir, { recursive: true, force: true });
    },
  };
}
