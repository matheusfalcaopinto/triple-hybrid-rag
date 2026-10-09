import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const projectRoot = resolve(new URL('..', import.meta.url).pathname);

test('frontend simulation tool result contract accepts nullable audit ids', async () => {
  const source = await readFile(
    resolve(projectRoot, 'src/api/services/simulations.ts'),
    'utf8'
  );

  assert.match(
    source,
    /audit_id\??:\s*string\s*\|\s*null/,
    'SimulationToolResult.audit_id must match backend schema string|null'
  );
});
