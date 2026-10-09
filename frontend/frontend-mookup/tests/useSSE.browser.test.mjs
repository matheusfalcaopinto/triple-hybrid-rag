import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

async function openFixture(page, url, entrypoint) {
  const failures = [];
  const attempts = 3;
  page.on('requestfailed', (request) => {
    failures.push({ path: new URL(request.url()).pathname, error: request.failure()?.errorText });
  });
  page.on('response', (response) => {
    if (response.status() >= 400) {
      failures.push({
        path: new URL(response.url()).pathname,
        status: response.status(),
        statusText: response.statusText(),
      });
    }
  });
  let lastError;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      await page.goto(url, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(
        (name) => typeof window[name] === 'function',
        entrypoint,
        { timeout: 10_000 }
      );
      return;
    } catch (error) {
      lastError = error;
    }
  }

  const state = await page.evaluate((name) => ({
    entrypointType: typeof window[name],
    readyState: document.readyState,
    visibilityState: document.visibilityState,
    moduleScripts: [...document.querySelectorAll('script[type="module"][src]')]
      .map((script) => new URL(script.src).pathname),
  }), entrypoint).catch(() => null);
  throw new Error(`Fixture initialization failed for ${entrypoint}: ${JSON.stringify({ failures, state, attempts })}`, {
    cause: lastError,
  });
}

test('AuthProvider owns canonical tenant selection, access refresh, pending writes and stale auth', async () => {
  const releaseBrowserLock = await acquireBrowserTestLock();
  let fixtureServer;
  let browser;
  try {
    fixtureServer = await startFixtureServer();
    browser = await launchChromium();
    const page = await browser.newPage();
    await openFixture(page, fixtureServer.url, 'runTenantAuthRegressionTest');
    const result = await page.evaluate(() => window.runTenantAuthRegressionTest());
    assert.deepEqual(result, { passed: true });
  } finally {
    if (browser) await browser.close();
    if (fixtureServer) await fixtureServer.close();
    await releaseBrowserLock();
  }
});

async function startFixtureServer() {
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-sse-browser-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: join(projectRoot, 'vite.config.ts'),
    cacheDir: join(tempDir, '.vite-sse-cache'),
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
    if (request.url?.startsWith('/__sse_hook_test.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__sse_hook_test.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>useSSE browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/useSSE.browser.fixture.tsx"></script>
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
    url: `http://127.0.0.1:${address.port}/__sse_hook_test.html`,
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

test('useSSE preserves one connection across rerenders and reconnects only for semantic changes', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSEHookRegressionTest');
    const result = await page.evaluate(() => window.runSSEHookRegressionTest());

    assert.equal(result.ticketRequests.length, 5);
    assert.deepEqual(
      result.ticketRequests.map((request) => request.establishmentId),
      ['est-a', 'est-b', 'est-a', 'est-a', 'est-a']
    );
    assert.deepEqual(
      result.eventSourceUrls,
      [
        'http://localhost:8000/api/v1/events/stream?ticket=ticket-1',
        'http://localhost:8000/api/v1/events/stream?ticket=ticket-2',
        'http://localhost:8000/api/v1/events/stream?ticket=ticket-4',
        'http://localhost:8000/api/v1/events/stream?ticket=ticket-5',
      ]
    );
    assert(result.callbackLog.includes('rerender-7:event:call.started'));
    assert(result.callbackLog.includes('rerender-7:call:call-latest'));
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

test('useSSE refreshes dashboard KPI queries for terminal call events', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSECallCompletionInvalidationTest');
    const result = await page.evaluate(() => window.runSSECallCompletionInvalidationTest());

    assert(result.dataRequestLog.includes('calls:list:est-a'));
    assert(result.dataRequestLog.includes('calls:detail:est-a:call-observed'));
    assert(result.dataRequestLog.includes('calls:transcript:est-a:call-observed'));
    assert(result.dataRequestLog.includes('calls:recording:est-a:call-observed'));
    assert(result.dataRequestLog.includes('calls:handoffs:est-a'));
    assert(result.dataRequestLog.includes('dashboard:kpis:est-a'));
    assert(result.dataRequestLog.includes('dashboard:call-volume:est-a'));
    assert.equal(
      result.dataRequestLog.some((entry) => entry.includes('est-b')),
      false
    );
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

test('useSSE does not replay settled initial reads after their observer unmounts', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSEUnmountedInitialReplayRegressionTest');
    const result = await page.evaluate(() => window.runSSEUnmountedInitialReplayRegressionTest());

    assert.deepEqual(result.artifactReplays, []);
    assert.deepEqual(result.closedStates, [true]);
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

test('useSSE retries transient initial ticket failures without looping on permanent gates', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSETicketFailureRegressionTest');
    const result = await page.evaluate(() => window.runSSETicketFailureRegressionTest());

    assert.equal(result.transient.ticketRequests, 2);
    assert.deepEqual(result.transient.eventSourceUrls, [
      'http://localhost:8000/api/v1/events/stream?ticket=ticket-2',
    ]);
    assert.deepEqual(result.unauthorized, { ticketRequests: 1, eventSourceCount: 0 });
    assert.deepEqual(result.forbidden, { ticketRequests: 1, eventSourceCount: 0 });
    assert.deepEqual(result.permanent400, { ticketRequests: 1, eventSourceCount: 0 });
    assert.deepEqual(result.permanent404, { ticketRequests: 1, eventSourceCount: 0 });
    assert.deepEqual(result.permanent422, { ticketRequests: 1, eventSourceCount: 0 });
    assert.deepEqual(result.noTenant, { ticketRequests: 0, eventSourceCount: 0 });
    assert.deepEqual(result.disabled, { ticketRequests: 0, eventSourceCount: 0 });
    assert.deepEqual(result.mock, { ticketRequests: 0, eventSourceCount: 0 });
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

test('useSSE exhausts ticket retry budget and invalidates pending retry timers on lifecycle changes', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSEAdvancedTicketRetryRegressionTest');
    const result = await page.evaluate(() => window.runSSEAdvancedTicketRetryRegressionTest());

    assert.deepEqual(result.exhausted, { ticketRequests: 4, eventSourceCount: 0 });
    assert.deepEqual(result.manualReconnect, {
      ticketRequests: 5,
      eventSourceUrls: ['http://localhost:8000/api/v1/events/stream?ticket=ticket-5'],
    });
    assert.deepEqual(result.tenantSwitch, {
      ticketRequests: 2,
      tenantRequests: ['est-a', 'est-b'],
      eventSourceUrls: ['http://localhost:8000/api/v1/events/stream?ticket=ticket-2'],
    });
    assert.deepEqual(result.disable, { ticketRequests: 1, eventSourceCount: 0 });
    assert.deepEqual(result.unmount, { ticketRequests: 1, eventSourceCount: 0 });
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

test('useSSE reconciles selected tenant queries on reconnect without accepting stale opens', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSEReconnectReconciliationRegressionTest');
    const result = await page.evaluate(() => window.runSSEReconnectReconciliationRegressionTest());

    assert.deepEqual(result.ticketTenants, ['est-a', 'est-a', 'est-b']);
    assert.deepEqual(result.staleOnOpenRefetches, []);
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

test('useSSE reconnect recovers rendered selected-tenant observers without refetching foreign tenant observers', async () => {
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

    await openFixture(page, fixtureServer.url, 'runSSERenderedReconnectRecoveryRegressionTest');
    const result = await page.evaluate(() => window.runSSERenderedReconnectRecoveryRegressionTest());

    assert(result.selectedRefetches.includes('calls:list:est-a'));
    assert(result.selectedRefetches.includes('calls:detail:est-a:call-observed'));
    assert(result.selectedRefetches.includes('calls:transcript:est-a:call-observed'));
    assert(result.selectedRefetches.includes('calls:recording:est-a:call-observed'));
    assert(result.selectedRefetches.includes('calls:handoffs:est-a'));
    assert(result.selectedRefetches.includes('dashboard:kpis:est-a'));
    assert(result.selectedRefetches.includes('dashboard:call-volume:est-a'));
    assert(result.selectedRefetches.includes('agents:list:est-a'));
    assert(result.selectedRefetches.includes('dashboard:agent-utilization:global'));
    assert.equal(
      result.selectedRefetches.some((entry) => entry.includes('est-b')),
      false
    );
    assert.deepEqual(result.staleOpenRefetches, []);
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
