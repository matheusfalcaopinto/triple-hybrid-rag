import { createServer } from 'node:http';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium, openBrowserFixture } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);
const artifactDir = process.env.MEMBERSHIP_SMOKE_ARTIFACT_DIR;

test('membership administration page owns member writes, failures, auth refresh, and tenant isolation', async () => {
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

    await openBrowserFixture(page, fixtureServer.url, 'runMembershipRegressionTest');
    const result = await page.evaluate(() => window.runMembershipRegressionTest());
    if (artifactDir) {
      await captureMembershipScreenshots(page);
    }

    assert.equal(result.apiMode, 'fake-controlled-api');
    assert.deepEqual(result.addExisting, {
      usersGet: 2,
      posts: 1,
      postBody: { email: 'existing.member@example.com', role: 'operator' },
      hasMemberRow: true,
      status: 'added',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.pendingInvite, {
      usersGet: 2,
      posts: 1,
      postBody: { email: 'pending.member@example.com', role: 'viewer' },
      status: 'pending',
      noticeSaysPending: true,
      noticeDisclosesNoEmail: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.addFailure, {
      usersGet: 1,
      posts: 1,
      emailValue: 'failing.member@example.com',
      roleValue: 'admin',
      hasError: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.roleSuccess, {
      usersGet: 2,
      patches: 1,
      patchBody: { role: 'viewer' },
      rowRole: 'viewer',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.roleFailure, {
      usersGet: 1,
      patches: 1,
      patchBody: { role: 'admin' },
      hasError: true,
      stillRendered: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.viewerReadOnly, {
      usersGet: 1,
      posts: 0,
      patches: 0,
      deletes: 0,
      addDisabledOrMissing: true,
      saveDisabledOrMissing: true,
      removeDisabledOrMissing: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.superuserViewer, {
      usersGet: 1,
      posts: 0,
      patches: 0,
      deletes: 0,
      addEnabled: true,
      saveEnabledAfterRoleChange: true,
      removeEnabled: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.superuserNoMemberships, {
      establishmentGet: 1,
      usersGet: 2,
      posts: 0,
      patches: 1,
      patchBody: { role: 'viewer' },
      addEnabled: true,
      saveEnabledAfterRoleChange: true,
      removeEnabled: true,
      globalWarning: true,
      selectedTenantSynthesized: false,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.removeMember, {
      usersGet: 2,
      deletes: 1,
      confirmMessages: 1,
      removedRowGone: true,
      accountStillLoaded: 'admin@example.com',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.removeCancel, {
      usersGet: 1,
      deletes: 0,
      confirmMessages: 1,
      rowStillRendered: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.selfDemoteCancel, {
      usersGet: 1,
      patches: 0,
      confirmMessages: 1,
      rowStillAdmin: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.selfRefreshFailure, {
      memberListRefetched: true,
      patches: 1,
      patchBody: { role: 'viewer' },
      meRequestsAtLeast: true,
      controlsFrozen: true,
      retryDidNotRepeatWrite: true,
      finalRole: 'viewer',
      unhandledRejections: 0,
    });
    assert.deepEqual(result.ownRemovalRefreshFailure, {
      memberListRefetched: true,
      deletes: 1,
      meRequestsAtLeast: true,
      currentMembershipRemovedFromAuth: true,
      controlsFrozen: true,
      retryDidNotRepeatDelete: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.lastAdminRoleFailure, {
      usersGet: 1,
      patches: 1,
      patchBody: { role: 'viewer' },
      hasError: true,
      rowStillAdmin: true,
      draftRolePreserved: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.lastAdminRemoveFailure, {
      usersGet: 1,
      deletes: 1,
      confirmMessages: 1,
      hasError: true,
      rowStillRendered: true,
      unhandledRejections: 0,
    });
    assert.deepEqual(result.mismatchedTenant, {
      meRequests: 1,
      establishmentGet: 0,
      usersGet: 0,
      writes: 0,
      showsMismatch: true,
      unhandledRejections: 0,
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
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-membership-admin-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: join(projectRoot, 'vite.config.ts'),
    cacheDir: join(tempDir, '.vite-membership-admin-cache'),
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
    if (request.url?.startsWith('/__membership_admin_test.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__membership_admin_test.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>membership administration browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/membership.browser.fixture.tsx"></script>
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
    url: `http://127.0.0.1:${address.port}/__membership_admin_test.html`,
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

async function captureMembershipScreenshots(page) {
  await page.addStyleTag({ url: new URL('/src/styles.css', page.url()).href });
  await page.evaluate(() => window.renderMembershipScreenshotSubject?.());
  await page.waitForFunction(() => document.body.textContent?.includes('Members'));
  await mkdir(artifactDir, { recursive: true });
  const originalViewport = page.viewportSize();
  try {
    for (const viewport of [{ width: 390, height: 844 }, { width: 768, height: 1024 }, { width: 1440, height: 900 }]) {
      await page.setViewportSize(viewport);
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.evaluate(() => new Promise((resolveFrame) => requestAnimationFrame(resolveFrame)));
      await page.screenshot({
        path: join(artifactDir, `membership-admin-${viewport.width}.png`),
        fullPage: true,
      });
    }
    await page.evaluate(() => window.renderGlobalMembershipScreenshotSubject?.());
    await page.waitForFunction(() => document.body.textContent?.includes('Global administration'));
    for (const viewport of [{ width: 390, height: 844 }, { width: 768, height: 1024 }, { width: 1440, height: 900 }]) {
      await page.setViewportSize(viewport);
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.evaluate(() => new Promise((resolveFrame) => requestAnimationFrame(resolveFrame)));
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
        `Global membership administration must fit the ${viewport.width}px viewport`);
      await page.screenshot({
        path: join(artifactDir, `membership-global-admin-${viewport.width}.png`),
        fullPage: true,
      });
    }
  } finally {
    if (originalViewport) await page.setViewportSize(originalViewport);
  }
}
