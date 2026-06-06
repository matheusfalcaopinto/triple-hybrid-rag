import assert from 'node:assert/strict';

import { readJsonResponse, resolveApiUrl } from '../src/hooks/apiUtils.ts';

const productionHistoryUrl = resolveApiUrl(
    '/v1/history',
    'https://dashboard.example.com:8009/api',
    'https://dashboard.example.com:8009/v1',
);

assert.equal(productionHistoryUrl, 'https://dashboard.example.com:8009/v1/history');
assert.equal(resolveApiUrl('/history', '/api', '/v1'), '/api/history');

assert.equal(await readJsonResponse(new Response(null, { status: 204 })), undefined);
assert.equal(
    await readJsonResponse(
        new Response('', {
            status: 200,
            headers: { 'content-length': '0' },
        }),
    ),
    undefined,
);

console.log('api routing regression passed');
