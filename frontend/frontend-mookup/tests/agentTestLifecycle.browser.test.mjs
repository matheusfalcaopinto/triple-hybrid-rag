import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium, openBrowserFixture } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

test('agent simulator clears route-owned state and ignores stale async results', async () => {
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

    await openBrowserFixture(page, fixtureServer.url, 'runAgentTestLifecycleRegressionTest');
    const result = await page.evaluate(() => window.runAgentTestLifecycleRegressionTest());

    assert.deepEqual(result.routeSwitch, {
      creationAgents: ['agent-a', 'agent-b'],
      turnSimulationIds: ['sim-agent-b'],
      ticketSimulationIds: ['sim-agent-b'],
      staleSimulationRendered: false,
      staleAgentMessageRendered: false,
      retainedInput: '',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.delayedRouteResults, {
      turnSimulationIds: ['sim-agent-a'],
      ticketSimulationIds: ['sim-agent-a'],
      staleTurnRendered: false,
      staleTicketRendered: false,
      pendingClearedForAgentB: true,
      draftPreservedAfterStaleFailure: 'new draft for agent b',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.unmountResults, {
      creationAgents: ['agent-a'],
      turnSimulationIds: [],
      ticketSimulationIds: [],
      unhandledRejections: 0,
    });
    assert.deepEqual(result.rejections, {
      create: {
        visibleError: true,
        inputRetained: 'create should fail',
        unhandledRejections: 0,
      },
      turn: {
        visibleError: true,
        inputPreservedAfterNewDraft: 'newer draft survives failed send',
        unhandledRejections: 0,
      },
      ticket: {
        visibleError: true,
        unhandledRejections: 0,
      },
    });
    assert.deepEqual(result.concurrentCreate, {
      creationAgents: ['agent-a'],
      turnSimulationIds: ['sim-agent-a'],
      ticketSimulationIds: ['sim-agent-a'],
      unhandledRejections: 0,
    });
    assert.equal(result.pendingDeadline.visibleError, true);
    assert.equal(result.pendingDeadline.textSubmitDisabled, true);
    assert.equal(result.pendingDeadline.voiceSubmitDisabled, true);
    assert.equal(result.pendingDeadline.unhandledRejections, 0);
    assert.ok(
      result.pendingDeadline.pendingTurnRecoveryRequests >= 2,
      `expected repeated bounded GET polling, got ${result.pendingDeadline.pendingTurnRecoveryRequests}`
    );
    assert.ok(
      result.pendingDeadline.elapsedMs < 2_000,
      `pending polling should use test instrumentation instead of waiting the real deadline, got ${result.pendingDeadline.elapsedMs}ms`
    );
    assert.deepEqual(result.recoveryServerError, {
      visibleTransientError: true,
      mislabeledNotFound: false,
      noReplacementPost: true,
      textSubmitDisabled: true,
      voiceSubmitDisabled: true,
      opaqueIdsPreserved: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.mediaCleanup, {
      socketsCreated: 1,
      firstSocketClosed: true,
      firstPeerClosed: true,
      localTracksStopped: true,
      renderedVoiceTicketCleared: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.unexpectedRequests, []);
    assert.equal(
      consoleMessages.some((message) => message.includes('Unexpected request')),
      false,
    );
  } finally {
    if (browser) await browser.close();
    if (fixtureServer) await fixtureServer.close();
    await releaseBrowserLock();
  }
});

async function startFixtureServer() {
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-agent-test-lifecycle-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: join(projectRoot, 'vite.config.ts'),
    cacheDir: join(tempDir, '.vite-agent-test-lifecycle-cache'),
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
    if (request.url?.startsWith('/__agent_test_lifecycle.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__agent_test_lifecycle.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>agent simulator lifecycle browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/agentTestLifecycle.browser.fixture.tsx"></script>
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
    url: `http://127.0.0.1:${address.port}/__agent_test_lifecycle.html`,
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
