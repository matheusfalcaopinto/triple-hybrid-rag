import assert from 'node:assert/strict';
import test from 'node:test';
import { waitForInitialSseReconciliation } from './browser-request-gates.mjs';

test('reload readiness cannot resolve while the initial SSE connection is unopened', async () => {
  const monitor = { connections: 0 };
  const pending = new Set();
  const readiness = waitForInitialSseReconciliation(monitor, pending);
  try {
    assert.equal(await Promise.race([
      readiness.then(() => 'ready'),
      new Promise(resolve => setImmediate(() => resolve('waiting'))),
    ]), 'waiting');
  } finally {
    monitor.connections = 1;
    await readiness;
  }
});

test('missing initial SSE connection fails closed with no request evidence discarded', async () => {
  const pending = new Set([{}]);
  await assert.rejects(
    waitForInitialSseReconciliation({ connections: 0 }, pending, 0),
    /timed out waiting for the initial dashboard SSE connection/
  );
  assert.equal(pending.size, 1);
});
