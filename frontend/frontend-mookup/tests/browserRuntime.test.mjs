import test from 'node:test';
import assert from 'node:assert/strict';
import { openBrowserFixture } from './browser-runtime.mjs';

test('openBrowserFixture retries pre-entrypoint navigation failures without replaying app assertions', async () => {
  const calls = [];
  const page = {
    async goto(url, options) {
      calls.push({ type: 'goto', url, options });
      if (calls.filter((call) => call.type === 'goto').length === 1) {
        throw new Error('net::ERR_NETWORK_CHANGED');
      }
    },
    async waitForFunction(_predicate, entrypoint, options) {
      calls.push({ type: 'waitForFunction', entrypoint, options });
    },
    locator() {
      return { innerText: async () => '' };
    },
  };

  await openBrowserFixture(page, 'http://fixture.invalid', 'runFixture', {
    attempts: 2,
    timeoutMs: 123,
  });

  assert.deepEqual(calls, [
    {
      type: 'goto',
      url: 'http://fixture.invalid',
      options: { waitUntil: 'domcontentloaded' },
    },
    {
      type: 'goto',
      url: 'http://fixture.invalid',
      options: { waitUntil: 'domcontentloaded' },
    },
    {
      type: 'waitForFunction',
      entrypoint: 'runFixture',
      options: { timeout: 123 },
    },
  ]);
});
