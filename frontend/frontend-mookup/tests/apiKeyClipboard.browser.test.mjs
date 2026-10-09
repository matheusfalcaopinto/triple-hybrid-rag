import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import react from '@vitejs/plugin-react';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium, openBrowserFixture } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

test('settings API key clipboard state is owned by awaited copy lifecycle', async (t) => {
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

    await openBrowserFixture(page, fixtureServer.url, 'runApiKeyClipboardRegressionTest');
    const result = await page.evaluate(() => window.runApiKeyClipboardRegressionTest());
    t.diagnostic(JSON.stringify(result));

    assert.equal(result.apiMode, 'fake-api-key-clipboard-api');
    assert.deepEqual(result.pendingNoCopied, {
      copiedBeforeResolve: false,
      resetTimersBeforeResolve: 0,
      copyCalls: 1,
      copiedText: 'op_live_pending_secret',
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.resolveSuccess, {
      copiedAfterResolve: true,
      resetTimersAfterResolve: 1,
      alertVisible: false,
      secretStillVisible: true,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.rejectedCopy, {
      copiedAfterReject: false,
      safeActionableError: true,
      secretStillVisible: true,
      leakedSecretInUi: false,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.unavailableClipboard, {
      copiedWithoutClipboard: false,
      safeActionableError: true,
      secretStillVisible: true,
      leakedSecretInUi: false,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.retryAfterFailure, {
      firstFailureVisible: true,
      retryCopied: true,
      errorCleared: true,
      secretStillVisible: true,
      copyCalls: 2,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.staleAfterClose, {
      modalClosed: true,
      staleCompletionDidNotReopenModal: true,
      noErrorAfterStaleCompletion: true,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.staleAfterReplacement, {
      newSecretVisible: true,
      staleCopyDidNotMarkNewKeyCopied: true,
      staleCopyDidNotOverwriteCopiedText: true,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.staleAfterTenantSwitch, {
      switchedTenant: true,
      modalClosedByTenantSwitch: true,
      oldSecretGone: true,
      staleCompletionDidNotSetCopied: true,
      noResetTimerScheduledForStaleCopy: true,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.staleAfterUnmount, {
      unmounted: true,
      staleCompletionAfterUnmountSafe: true,
      noResetTimerScheduledAfterUnmount: true,
      noMountedModalAfterStaleCompletion: true,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.deepEqual(result.timerOwnership, {
      newSecretVisible: true,
      newKeyInitiallyNotCopied: true,
      oldCopyScheduledResetTimer: true,
      newCopyCopiedBeforeOldTimer: true,
      oldTimerDidNotClearNewCopiedState: true,
      newCopyTimerStillOwnedByNewKey: true,
      unhandledRejections: 0,
      windowErrors: 0,
    });
    assert.equal(
      consoleMessages.some((message) => message.includes('Unexpected request')),
      false
    );
    assert.deepEqual(result.unexpectedRequests, []);
  } finally {
    if (browser) await browser.close();
    if (fixtureServer) await fixtureServer.close();
    await releaseBrowserLock();
  }
});

async function startFixtureServer() {
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-api-key-clipboard-'));
  const envDir = join(tempDir, 'empty-env');
  const vite = await createViteServer({
    root: projectRoot,
    configFile: false,
    envDir,
    cacheDir: join(tempDir, '.vite-api-key-clipboard-cache'),
    appType: 'custom',
    logLevel: 'error',
    plugins: [react()],
    define: {
      'import.meta.env.MODE': JSON.stringify('test'),
      'import.meta.env.DEV': JSON.stringify(false),
      'import.meta.env.PROD': JSON.stringify(false),
      'import.meta.env.SSR': JSON.stringify(false),
      'import.meta.env.VITE_API_BASE_URL': JSON.stringify('http://localhost:8000'),
      'import.meta.env.VITE_ENABLE_MOCK_DATA': JSON.stringify('false'),
    },
    server: {
      middlewareMode: true,
      hmr: false,
    },
  });

  const server = createServer((request, response) => {
    if (request.url?.startsWith('/__api_key_clipboard_test.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__api_key_clipboard_test.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>API key clipboard browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/apiKeyClipboard.browser.fixture.tsx"></script>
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
    url: `http://127.0.0.1:${address.port}/__api_key_clipboard_test.html`,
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
