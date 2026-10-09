import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');

test('agent detail and version hooks are tenant partitioned and ownership checked', () => {
  const hooks = read('../src/api/hooks/useAgents.ts');

  assert.match(hooks, /detail:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /versions:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /function assertSelectedEstablishmentAgent/);
  assert.match(hooks, /agent\.establishment_id !== establishmentId/);
  assert.match(hooks, /const establishmentId = useEstablishmentId\(\)/);
  assert.match(hooks, /queryKey: agentKeys\.detail\(id, establishmentId\)/);
  assert.match(hooks, /queryKey: agentKeys\.versions\(agentId, establishmentId\)/);
  assert.match(hooks, /enabled: !!id && !!establishmentId/);
  assert.match(hooks, /enabled: !!agentId && !!establishmentId/);
});

test('call detail, transcript, and recording hooks require selected tenant and validate parent call', () => {
  const hooks = read('../src/api/hooks/useCalls.ts');

  assert.match(hooks, /detail:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /transcript:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /recording:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /function assertSelectedEstablishmentCall/);
  assert.match(hooks, /call\.establishment_id !== establishmentId/);
  assert.match(hooks, /queryKey: callKeys\.detail\(id, establishmentId\)/);
  assert.match(hooks, /queryKey: callKeys\.transcript\(id, establishmentId\)/);
  assert.match(hooks, /queryKey: callKeys\.recording\(id, establishmentId\)/);
  assert.match(hooks, /assertSelectedEstablishmentCall\(call, establishmentId as string\);\s*return callsApi\.getTranscript\(id\)/);
  assert.match(hooks, /assertSelectedEstablishmentCall\(call, establishmentId as string\);\s*return callsApi\.getRecording\(id\)/);
  assert.match(hooks, /enabled: !!id && !!establishmentId/);
  assert.match(hooks, /enabled: enabled && !!id && !!establishmentId/);
});

test('campaign detail and stats hooks use selected tenant and reject foreign resources', () => {
  const hooks = read('../src/api/hooks/useCampaigns.ts');

  assert.match(hooks, /detail:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /stats:\s*\(id: string, establishmentId\?: string \| null\)/);
  assert.match(hooks, /function assertSelectedEstablishmentCampaign/);
  assert.match(hooks, /campaign\.establishment_id !== establishmentId/);
  assert.match(hooks, /const selectedEstablishmentId = useEstablishmentId\(\)/);
  assert.match(hooks, /queryKey: campaignKeys\.detail\(id, establishmentId\)/);
  assert.match(hooks, /queryKey: campaignKeys\.stats\(id, establishmentId\)/);
  assert.match(hooks, /enabled: !!id && !!establishmentId/);
});

test('tenant-aware detail keys preserve id-prefix invalidations', () => {
  const hooks = [
    read('../src/api/hooks/useAgents.ts'),
    read('../src/api/hooks/useCalls.ts'),
    read('../src/api/hooks/useCampaigns.ts'),
  ].join('\n');

  assert.match(hooks, /agentKeys\.detail\(id\)/);
  assert.match(hooks, /agentKeys\.detail\(agentId\)/);
  assert.match(hooks, /callKeys\.details\(\), id, 'transcript'/);
  assert.match(hooks, /callKeys\.details\(\), id, 'recording'/);
  assert.match(hooks, /campaignKeys\.detail\(id\)/);
});

test('establishment details do not render absent metrics as measured zeros', () => {
  const page = read('../src/pages/establishments/EstablishmentDetails.tsx');

  assert.match(page, /function renderCountMetric\(value: number \| undefined\)/);
  assert.match(page, /return value\.toLocaleString\(\)/);
  assert.match(page, /return 'Unavailable'/);
  assert.match(page, /Agent count unavailable|Member count unavailable/);
  assert.match(page, /Cost contract unavailable/);
  assert.doesNotMatch(page, /agent_count \?\? 0/);
  assert.doesNotMatch(page, /member_count \?\? 0/);
  assert.doesNotMatch(page, /: '\$0\.00'/);
});
