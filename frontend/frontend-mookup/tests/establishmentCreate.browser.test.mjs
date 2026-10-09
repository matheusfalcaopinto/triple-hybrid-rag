import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium, openBrowserFixture } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

test('establishment creation refreshes access and owns stale async lifecycle', async () => {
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

    await openBrowserFixture(page, fixtureServer.url, 'runEstablishmentCreateRegressionTest');
    const result = await page.evaluate(() => window.runEstablishmentCreateRegressionTest());

    assert.equal(result.apiMode, 'fake-controlled-api');
    assert.deepEqual(result.success, {
      posts: 1,
      meRequests: 2,
      currentTenant: 'est-existing',
      memberships: ['est-existing', 'est-created'],
      path: '/establishments/est-created',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.postFailure, {
      posts: 1,
      meRequests: 1,
      path: '/establishments/new',
      nameValue: 'Failure Tenant',
      slugValue: 'failure-tenant',
      hasFailureMessage: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.refreshFailure, {
      posts: 1,
      meRequests: 3,
      path: '/establishments/est-created',
      memberships: ['est-existing', 'est-created'],
      hasCreatedButRefreshFailedMessage: true,
      refreshButtonRetriesOnlyGet: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.unmountDuringCreate, {
      posts: 1,
      meRequests: 1,
      path: '/other',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.unmountDuringRefresh, {
      posts: 1,
      meRequests: 2,
      path: '/other',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.duplicatePendingSubmit, {
      posts: 1,
      meRequests: 1,
      path: '/establishments/new',
      pendingPosts: 1,
      unhandledRejections: 0,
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
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-establishment-create-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: join(projectRoot, 'vite.config.ts'),
    cacheDir: join(tempDir, '.vite-establishment-create-cache'),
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
    if (request.url?.startsWith('/__establishment_create_test.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__establishment_create_test.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>establishment create browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/establishmentCreate.browser.fixture.tsx"></script>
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
    url: `http://127.0.0.1:${address.port}/__establishment_create_test.html`,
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
