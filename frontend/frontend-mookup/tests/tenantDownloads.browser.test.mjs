import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium, openBrowserFixture } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

test('tenant download guards suppress stale blob completions after route and tenant changes', async () => {
  const releaseBrowserLock = await acquireBrowserTestLock();
  let fixtureServer;
  let browser;

  try {
    fixtureServer = await startFixtureServer();
    browser = await launchChromium();
    const page = await browser.newPage();
    const consoleMessages = [];
    page.on('console', (message) => {
      consoleMessages.push(`${message.type()}: ${message.text()}`);
    });
    page.on('pageerror', (error) => {
      throw error;
    });

    await openBrowserFixture(page, fixtureServer.url, 'runTenantDownloadRegressionTest');
    const result = await page.evaluate(() => window.runTenantDownloadRegressionTest());

    assert.equal(result.apiMode, 'fake-controlled-api');
    assert.deepEqual(result.call.unmount, {
      clicks: 0,
      objectUrls: 0,
      revokedUrls: 0,
      pendingDownloads: 0,
    });
    assert.deepEqual(result.call.routeResourceChange, {
      clicks: 0,
      objectUrls: 0,
      revokedUrls: 0,
      pendingDownloads: 0,
    });
    assert.deepEqual(result.call.tenantChange, {
      clicks: 0,
      objectUrls: 0,
      revokedUrls: 0,
      pendingDownloads: 0,
    });
    assert.deepEqual(result.call.liveSamePage, {
      clicks: 1,
      objectUrls: 1,
      revokedUrls: 1,
      downloads: ['call-call-a-recording'],
      pendingDownloads: 0,
    });
    assert.deepEqual(result.report.unmount, {
      clicks: 0,
      objectUrls: 0,
      revokedUrls: 0,
      pendingDownloads: 0,
    });
    assert.deepEqual(result.report.tenantChange, {
      clicks: 0,
      objectUrls: 0,
      revokedUrls: 0,
      pendingDownloads: 0,
    });
    assert.deepEqual(result.report.liveSamePage, {
      clicks: 1,
      objectUrls: 1,
      revokedUrls: 1,
      downloads: ['calls-est-a-7d.csv'],
      pendingDownloads: 0,
    });
    assert.equal(
      consoleMessages.some((message) => message.includes('Unexpected request')),
      false
    );
  } finally {
    if (browser) await browser.close();
    if (fixtureServer) await fixtureServer.close();
    await releaseBrowserLock();
  }
});

async function startFixtureServer() {
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-tenant-downloads-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: join(projectRoot, 'vite.config.ts'),
    cacheDir: join(tempDir, '.vite-tenant-downloads-cache'),
    appType: 'custom',
    logLevel: 'error',
    define: {
      'import.meta.env.VITE_API_BASE_URL': JSON.stringify('http://localhost:8000'),
      'import.meta.env.VITE_ENABLE_MOCK_DATA': JSON.stringify('false'),
    },
    server: {
      middlewareMode: true,
      hmr: false,
    },
  });

  const server = createServer((request, response) => {
    if (request.url?.startsWith('/__tenant_downloads_test.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__tenant_downloads_test.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>tenant download browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/tenantDownloads.browser.fixture.tsx"></script>
  </body>
</html>`
        );
        response.statusCode = 200;
        response.setHeader('Content-Type', 'text/html; charset=utf-8');
        response.end(html);
      })().catch((error) => {
        response.statusCode = 500;
        response.end(String(error?.stack ?? error));
      });
      return;
    }

    vite.middlewares(request, response, () => {
      response.statusCode = 404;
      response.end('Not found');
    });
  });

  await new Promise((resolveListen) => {
    server.listen(0, '127.0.0.1', resolveListen);
  });

  const address = server.address();
  assert(address && typeof address === 'object');

  return {
    url: `http://127.0.0.1:${address.port}/__tenant_downloads_test.html`,
    async close() {
      await new Promise((resolveClose, rejectClose) => {
        server.close((error) => {
          if (error) {
            rejectClose(error);
            return;
          }
          resolveClose();
        });
      });
      await vite.close();
      await rm(tempDir, { recursive: true, force: true });
    },
  };
}
