import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test from 'node:test';
import { acquireBrowserTestLock, launchChromium } from './browser-runtime.mjs';
import { attachNetworkDiagnostics } from './browser-network-diagnostics.mjs';
import { waitForInitialSseReconciliation, waitForPendingApiRequests } from './browser-request-gates.mjs';

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

async function bounded(promise) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('fixture event did not arrive within five seconds')), 5_000);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

async function waitForNetworkEvidence(diagnostics, predicate) {
  const deadline = Date.now() + 5_000;
  while (!predicate(diagnostics.snapshot())) {
    assert.ok(Date.now() < deadline, JSON.stringify(diagnostics.snapshot()));
    await new Promise(resolve => setTimeout(resolve, 20));
  }
}

function completeResponses(responses) {
  for (const response of responses) {
    if (!response.destroyed && !response.writableEnded) {
      response.writeHead(200, { 'Content-Type': 'text/plain' }).end('complete');
    }
  }
}

async function assertStillWaiting(readiness) {
  assert.equal(await Promise.race([
    readiness.then(() => 'ready'),
    new Promise(resolve => setImmediate(() => resolve('waiting'))),
  ]), 'waiting');
}

async function startFixture() {
  const eventStream = deferred();
  const apiRequest = deferred();
  const initialRequests = deferred();
  const heldResponses = [];
  const server = createServer((request, response) => {
    const url = new URL(request.url, 'http://fixture.local');
    if (url.pathname === '/events') {
      eventStream.resolve(response);
      return;
    }
    if (url.pathname.startsWith('/api/v1/')) {
      heldResponses.push(response);
      if (url.searchParams.has('token')) apiRequest.resolve(response);
      if (heldResponses.length === 3) initialRequests.resolve();
      return;
    }
    if (url.pathname === '/favicon.ico') {
      response.writeHead(204).end();
      return;
    }
    response.writeHead(200, { 'Content-Type': 'text/html' });
    response.end(`<!doctype html><html><body>Request ownership fixture<script>
      window.startSseReload = (reloadImmediately = true) => {
        const source = new EventSource('/events');
        source.onopen = () => {
          for (const name of ['calls', 'dashboard/kpis', 'dashboard/call-volume']) {
            void fetch('/api/v1/' + name + '?ticket=inert-fixture-secret').catch(() => {});
          }
          console.log('[SSE] Connected');
          if (reloadImmediately) location.reload();
        };
      };
      window.startPending = () => {
        window.pendingFetch = fetch('/api/v1/dashboard/kpis?token=inert-new-secret')
          .then(response => response.text()).then(() => { window.fetchFinished = true; });
      };
    </script></body></html>`);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return {
    url: `http://127.0.0.1:${server.address().port}/dashboard`,
    eventStream,
    apiRequest,
    initialRequests,
    heldResponses,
    async close() {
      server.closeAllConnections();
      await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    },
  };
}

test('initial SSE reconciliation settles before reload without hiding old or new request hangs', async (t) => {
  const releaseLock = await acquireBrowserTestLock();
  let fixture;
  let browser;
  let diagnostics;
  try {
    fixture = await startFixture();
    browser = await launchChromium();
    const page = await browser.newPage();
    diagnostics = await attachNetworkDiagnostics(page);
    // Match the product smoke's unrelated external asset interception.
    await page.route('https://fonts.googleapis.com/**', route => route.fulfill({ body: '' }));
    const pending = new Set();
    const timeline = [];
    const monitor = { connections: 0 };
    page.on('console', (message) => {
      if (message.type() === 'log' && message.text() === '[SSE] Connected') monitor.connections += 1;
    });
    for (const eventName of ['request', 'requestfinished', 'requestfailed']) {
      page.on(eventName, (request) => {
        const path = new URL(request.url()).pathname;
        if (!path.startsWith('/api/v1/')) return;
        if (eventName === 'request') pending.add(request);
        else pending.delete(request);
        timeline.push({ event: eventName, path });
      });
    }
    await page.goto(fixture.url);
    const oldLoader = diagnostics.snapshot().mainLoaderId;
    const readiness = waitForInitialSseReconciliation(monitor, pending);
    // Keep failures handled even if another assertion exits the fixture first.
    void readiness.catch(() => {});
    await page.evaluate(() => window.startSseReload(false));
    const stream = await bounded(fixture.eventStream.promise);
    assert.equal(pending.size, 0, 'stream is not a finite API request');
    await assertStillWaiting(readiness);
    stream.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
    stream.flushHeaders();
    await bounded(fixture.initialRequests.promise);
    await waitForNetworkEvidence(diagnostics, snapshot => snapshot.requests.length === 3);
    assert.equal(pending.size, 3);
    await assertStillWaiting(readiness);
    completeResponses(fixture.heldResponses);
    await readiness;
    assert.equal(pending.size, 0);
    await waitForNetworkEvidence(diagnostics, snapshot => snapshot.requests.every(request => request.state === 'finished'));
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitForNetworkEvidence(diagnostics, snapshot => snapshot.mainLoaderId !== oldLoader);
    await waitForPendingApiRequests(pending);
    assert.equal(diagnostics.snapshot().requests.filter(request => request.loaderId === oldLoader).length, 3,
      'old-document evidence must be retained');

    const nextRequest = page.waitForRequest(request => request.url().includes('/api/v1/dashboard/kpis'));
    await page.evaluate(() => window.startPending());
    await nextRequest;
    await bounded(fixture.apiRequest.promise);
    const currentLoader = diagnostics.snapshot().mainLoaderId;
    await waitForNetworkEvidence(diagnostics, snapshot => snapshot.requests.some(request => request.loaderId === currentLoader));
    const currentRequests = diagnostics.snapshot().requests.filter(request => request.loaderId === currentLoader);
    assert.equal(currentRequests.length, 1);
    assert.equal(currentRequests[0].state, 'pending');
    await page.evaluate(() => history.pushState({}, '', '/another-route'));
    assert.equal(diagnostics.snapshot().mainLoaderId, currentLoader, 'SPA navigation is not a new document');
    assert.equal(diagnostics.snapshot().requests.find(request => request.loaderId === currentLoader).state, 'pending');
    await assert.rejects(waitForPendingApiRequests(pending), /timed out waiting for 1 page API request/);
    assert.equal(pending.size, 1, 'a same-document navigation must not discard a hung request');
    assert.doesNotMatch(JSON.stringify(diagnostics.snapshot()), /inert-fixture-secret|inert-new-secret|\?ticket=|\?token=/);

    completeResponses(fixture.heldResponses);
    await page.waitForFunction(() => window.fetchFinished === true);
    await waitForPendingApiRequests(pending);
    await waitForNetworkEvidence(diagnostics, snapshot => snapshot.requests.every(request => request.state === 'finished'));
    t.diagnostic(JSON.stringify({ timeline, cdp: diagnostics.snapshot() }));
  } finally {
    await diagnostics?.close().catch(() => {});
    await browser?.close();
    await fixture?.close();
    await releaseLock();
  }
});
