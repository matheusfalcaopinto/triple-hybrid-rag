import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium, openBrowserFixture } from './browser-runtime.mjs';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

async function startFixtureServer() {
  const tempDir = await mkdtemp(join(tmpdir(), 'opencall-webrtc-browser-'));
  const vite = await createViteServer({
    root: projectRoot,
    configFile: join(projectRoot, 'vite.config.ts'),
    cacheDir: join(tempDir, '.vite-webrtc-cache'),
    appType: 'custom',
    logLevel: 'error',
    server: {
      middlewareMode: true,
      hmr: false,
    },
  });

  const server = createServer((request, response) => {
    if (request.url?.startsWith('/__webrtc_hook_test.html')) {
      void (async () => {
        const html = await vite.transformIndexHtml(
          request.url ?? '/__webrtc_hook_test.html',
          `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>useWebRTCSignaling browser regression</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/tests/useWebRTCSignaling.browser.fixture.tsx"></script>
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

    if (request.url === '/favicon.ico') {
      response.statusCode = 204;
      response.end();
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
    url: `http://127.0.0.1:${address.port}/__webrtc_hook_test.html`,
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

test('useWebRTCSignaling owns stale async media, socket, and peer lifecycles', async () => {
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

    await openBrowserFixture(page, fixtureServer.url, 'runWebRTCSignalingRegressionTest');
    const result = await page.evaluate(() => window.runWebRTCSignalingRegressionTest());

    assert.equal(result.lateMedia.socketsCreated, 0);
    assert.equal(result.lateMedia.trackStopped, true);
    assert.equal(result.lateMedia.status, 'closed');
    assert.deepEqual(result.commandReadiness.duringMedia.sentCommands, []);
    assert.equal(result.commandReadiness.duringMedia.operatorState, 'idle');
    assert.deepEqual(result.commandReadiness.duringConnecting.sentCommands, []);
    assert.equal(result.commandReadiness.duringConnecting.operatorState, 'idle');
    assert.deepEqual(result.commandReadiness.sentDuringConnecting, []);
    assert.deepEqual(result.commandReadiness.duringNegotiating.sentCommands, []);
    assert.equal(result.commandReadiness.duringNegotiating.operatorState, 'idle');
    assert.deepEqual(result.commandReadiness.sentDuringNegotiating, []);
    assert.deepEqual(result.connectedCommand.sentCommands, ['takeover', 'unmute']);
    assert.deepEqual(result.connectedCommand.ackedCommands, ['takeover', 'unmute']);
    assert.equal(result.connectedCommand.operatorState, 'live');
    assert.equal(result.connectedCommand.operatorAudioActive, true);
    assert.deepEqual(
      result.connectedCommand.commandMessages.map((message) => message.type),
      ['takeover', 'unmute']
    );
    assert.deepEqual(result.commandSendFailure.sentCommands, []);
    assert.equal(result.commandSendFailure.operatorState, 'idle');
    assert.equal(result.commandSendFailure.status, 'error');
    assert.equal(result.commandSendFailure.error, 'Signaling WebSocket failed');
    assert.deepEqual(result.commandSendFailure.commandMessages, []);
    assert.deepEqual(result.unmuteAckDependency.beforeTakeover.sentCommands, []);
    assert.equal(result.unmuteAckDependency.beforeTakeover.operatorState, 'idle');
    assert.deepEqual(result.unmuteAckDependency.messagesBeforeTakeover, []);
    assert.deepEqual(result.unmuteAckDependency.afterEarlyUnmuteAck.ackedCommands, []);
    assert.equal(result.unmuteAckDependency.afterEarlyUnmuteAck.operatorState, 'idle');
    assert.deepEqual(result.unmuteAckDependency.afterUnackedTakeoverAttempt.sentCommands, ['takeover']);
    assert.deepEqual(
      result.unmuteAckDependency.messagesBeforeTakeoverAck.map((message) => message.type),
      ['takeover']
    );
    assert.deepEqual(result.unmuteAckDependency.afterTakeoverAck.sentCommands, ['takeover', 'unmute']);
    assert.deepEqual(
      result.unmuteAckDependency.commandMessages.map((message) => message.type),
      ['takeover', 'unmute']
    );
    assert.equal(result.staleSocket.statusAfterOldClose, 'connecting');
    assert.equal(result.staleSocket.statusAfterOldError, 'connecting');
    assert.equal(result.inFlightSignal.statusAfterStaleFailure, 'connecting');
    assert.equal(result.inFlightSignal.replacementSocketClosed, false);
    assert.equal(result.engineError.status, 'error');
    assert.equal(result.engineError.error, 'WebRTC unavailable');
    assert.equal(result.engineError.rawDetailLeaked, false);
    assert.equal(result.engineError.trackStopped, true);
    assert.equal(result.engineError.socketClosed, true);
    assert.equal(result.engineError.peerClosed, true);
    assert.equal(result.staleEngineError.statusAfterStaleError, 'connecting');
    assert.equal(result.staleEngineError.replacementSocketClosed, false);
    assert.equal(result.staleTrack.replacementRemoteTrackCount, 0);
    assert.equal(result.socketCleanup.errorTrackStopped, true);
    assert.equal(result.socketCleanup.closeTrackStopped, true);
    assert.equal(result.openFailure.status, 'error');
    assert.equal(result.openFailure.trackStopped, true);
    assert.equal(result.connectionGate.statusAfterAnswer, 'negotiating');
    assert.equal(result.connectionGate.statusAfterTrack, 'negotiating');
    assert.equal(result.connectionGate.statusAfterPeerConnected, 'connected');
    assert.deepEqual(result.unhandledRejections, []);
    assert.deepEqual(consoleMessages.filter((message) => message.startsWith('error:')), []);

    const handoffReadiness = await page.evaluate(() => window.runHandoffsQueueReadinessRegressionTest());
    const canonicalWebSocketUrl = new URL(
      '/api/v1/calls/handoffs/handoff-product-browser/signaling',
      'http://localhost:8000'
    );
    canonicalWebSocketUrl.protocol = 'ws:';
    canonicalWebSocketUrl.searchParams.set('ticket', 'ticket-browser');
    assert.equal(handoffReadiness.openedSocketUrl, canonicalWebSocketUrl.toString());
    assert.match(
      handoffReadiness.renderedSignalingText,
      /\/api\/v1\/calls\/handoffs\/handoff-product-browser\/signaling\?ticket=ticket-browser/
    );
    assert.doesNotMatch(handoffReadiness.openedSocketUrl, /realengine-browser|\/v2\/handoffs\//);
    assert.doesNotMatch(handoffReadiness.renderedSignalingText, /realengine-browser|\/v2\/handoffs\//);
    assert.deepEqual(handoffReadiness.beforeStart, {
      introComplete: true,
      takeover: true,
      unmute: true,
      mute: true,
      hangup: true,
    });
    assert.deepEqual(handoffReadiness.whileConnecting, {
      introComplete: true,
      takeover: true,
      unmute: true,
      mute: true,
      hangup: true,
    });
    assert.deepEqual(handoffReadiness.whileNegotiating, {
      introComplete: true,
      takeover: true,
      unmute: true,
      mute: true,
      hangup: true,
    });
    assert.deepEqual(handoffReadiness.afterConnected, {
      introComplete: false,
      takeover: false,
      unmute: true,
      mute: false,
      hangup: false,
    });
    assert.deepEqual(handoffReadiness.afterTakeoverSent, {
      introComplete: false,
      takeover: false,
      unmute: true,
      mute: false,
      hangup: false,
    });
    assert.deepEqual(handoffReadiness.afterTakeoverAck, {
      introComplete: false,
      takeover: false,
      unmute: false,
      mute: false,
      hangup: false,
    });

    const renewalRetry = await page.evaluate(() => window.runHandoffTicketRenewalRetryRegressionTest());
    const firstRetryUrl = new URL(
      '/api/v1/calls/handoffs/handoff-product-browser/signaling',
      'http://localhost:8000'
    );
    firstRetryUrl.protocol = 'ws:';
    firstRetryUrl.searchParams.set('ticket', 'ticket-renew-1');
    const secondRetryUrl = new URL(firstRetryUrl);
    secondRetryUrl.searchParams.set('ticket', 'ticket-renew-2');
    assert.equal(renewalRetry.firstSocketUrl, firstRetryUrl.toString());
    assert.equal(renewalRetry.retrySocketUrl, secondRetryUrl.toString());
    assert.equal(renewalRetry.handoffMediaTicketPosts, 2);
    assert.equal(renewalRetry.socketCount, 2);
    assert.equal(renewalRetry.activeButtonDisabled, true);

    const renewalStale = await page.evaluate(() => window.runHandoffTicketRenewalStaleRegressionTest());
    assert.equal(renewalStale.tenantClearedSocketCount, 0);
    assert.equal(renewalStale.unmountRenewalPosts, 1);
    assert.equal(renewalStale.socketCountAfterEndClaimSwitchAndUnmount, 0);

    const renewalDoubleClick = await page.evaluate(() =>
      window.runHandoffTicketRenewalDoubleClickRegressionTest()
    );
    assert.equal(renewalDoubleClick.handoffMediaTicketPosts, 1);
    assert.equal(renewalDoubleClick.pendingRenewals, 1);
    assert.equal(renewalDoubleClick.socketCount, 1);

    const renewalFailure = await page.evaluate(() =>
      window.runHandoffTicketRenewalFailureRegressionTest()
    );
    assert.equal(renewalFailure.handoffMediaTicketPosts, 1);
    assert.equal(renewalFailure.visibleError, true);
    assert.equal(renewalFailure.socketCount, 0);

    const expiredRenewal = await page.evaluate(() => window.runHandoffTicketExpiredRegressionTest());
    assert.equal(expiredRenewal.handoffMediaTicketPosts, 1);
    assert.equal(expiredRenewal.visibleError, true);
    assert.equal(expiredRenewal.socketCount, 0);
    assert.equal(expiredRenewal.preRenewalTicketRendered, true);
    assert.equal(expiredRenewal.staleTicketReused, false);

    const mismatchedRenewal = await page.evaluate(() =>
      window.runHandoffTicketMismatchedRegressionTest()
    );
    assert.equal(mismatchedRenewal.handoffMediaTicketPosts, 1);
    assert.equal(mismatchedRenewal.visibleError, true);
    assert.equal(mismatchedRenewal.socketCount, 0);

    const localTerminal = await page.evaluate(() =>
      window.runHandoffLocalTerminalLifecycleRegressionTest()
    );
    assert.equal(localTerminal.handoffCancelPosts, 1);
    assert.equal(localTerminal.handoffDeclinePosts, 1);
    assert.equal(localTerminal.cancelSocketClosed, true);
    assert.equal(localTerminal.cancelPeerClosed, true);
    assert.equal(localTerminal.declineSocketClosed, true);
    assert.equal(localTerminal.declinePeerClosed, true);

    const pendingTerminal = await page.evaluate(() =>
      window.runHandoffPendingTerminalInvalidationRegressionTest()
    );
    assert.equal(pendingTerminal.handoffCancelPosts, 1);
    assert.equal(pendingTerminal.handoffMediaTicketPosts, 1);
    assert.equal(pendingTerminal.socketCount, 0);
    assert.equal(pendingTerminal.visibleRenewalError, false);

    const delayedClaim = await page.evaluate(() =>
      window.runHandoffDelayedClaimLifecycleRegressionTest()
    );
    assert.equal(delayedClaim.operatorSessionAfterLogout, false);
    assert.equal(delayedClaim.operatorUnmountSocketCount, 0);
    assert.equal(delayedClaim.operatorUnmountClaimPosts, 0);
    assert.equal(
      delayedClaim.queueRequestsAfterClaimUnmount,
      delayedClaim.queueRequestsBeforeClaimUnmount
    );
    assert.equal(delayedClaim.socketCount, 0);

    const remoteTerminal = await page.evaluate(() =>
      window.runHandoffRemoteTerminalLifecycleRegressionTest()
    );
    assert.equal(remoteTerminal.survivedStaleAbsence, true);
    assert.equal(remoteTerminal.remoteTerminalCleared, true);

    const firstFreshDisappearance = await page.evaluate(() =>
      window.runHandoffFirstFreshPostClaimDisappearanceRegressionTest()
    );
    assert.equal(firstFreshDisappearance.handoffMediaTicketPosts, 1);
    assert.equal(firstFreshDisappearance.socketCount, 0);
    assert.equal(firstFreshDisappearance.visibleRenewalError, false);

    const failedRefresh = await page.evaluate(() =>
      window.runHandoffFailedPostClaimRefreshRegressionTest()
    );
    assert.equal(failedRefresh.failedRefreshPreservedClaim, true);
    assert.equal(failedRefresh.laterSuccessClearedClaim, true);
  } finally {
    if (browser) await browser.close();
    if (fixtureServer) await fixtureServer.close();
    await releaseBrowserLock();
  }
});
