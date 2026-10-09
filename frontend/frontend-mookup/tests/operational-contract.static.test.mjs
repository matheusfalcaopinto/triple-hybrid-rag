import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');

test('agent simulator uses simulation endpoints and not the legacy agent test endpoint', () => {
  const page = read('../src/pages/agents/AgentTest.tsx');
  const service = read('../src/api/services/simulations.ts');
  const agentsService = read('../src/api/services/agents.ts');

  assert.match(service, /\/agents\/\$\{agentId\}\/simulations/);
  assert.match(service, /\/simulations\/\$\{simulationId\}\/turns/);
  assert.match(service, /\/simulations\/\$\{simulationId\}\/voice-ticket/);
  assert.match(service, /allow_live_provider:\s*false/);
  assert.match(page, /provider_mode:\s*'fake'/);
  assert.doesNotMatch(page + service + agentsService, /\/agents\/\$\{[^}]+\}\/test/);
});

test('handoff queue exposes operator session, claim, decline, cancel, and ticket websocket URL', () => {
  const service = read('../src/api/services/calls.ts');
  const page = read('../src/pages/handoffs/HandoffsQueue.tsx');
  const callsHooks = read('../src/api/hooks/useCalls.ts');
  const hook = read('../src/api/hooks/useWebRTCSignaling.ts');

  assert.match(service, /\/calls\/handoffs\/queue/);
  assert.match(service, /\/calls\/handoffs\/operator-session/);
  assert.match(service, /\/calls\/handoffs\/\$\{handoffId\}\/claim/);
  assert.match(service, /\/calls\/handoffs\/\$\{handoffId\}\/decline/);
  assert.match(service, /\/calls\/handoffs\/\$\{handoffId\}\/cancel/);
  assert.match(service, /searchParams\.set\('ticket', ticket\)/);
  assert.match(hook, /getUserMedia/);
  assert.match(hook, /RTCPeerConnection/);
  assert.match(hook, /setRemoteDescription/);
  assert.match(hook, /addIceCandidate/);
  assert.match(hook, /OperatorCommand = 'intro_complete' \| 'mute' \| 'unmute' \| 'takeover' \| 'hangup'/);
  assert.match(hook, /sendCommand: \(command: OperatorCommand\)/);
  assert.match(hook, /sendJson\(\{ type: command \}\)/);
  assert.match(hook, /ackedCommands\.includes\('takeover'\)/);
  assert.match(hook, /ackedCommands\.includes\('unmute'\)/);
  assert.match(page, /useWebRTCSignaling/);
  assert.match(page, /media\.sendCommand\('intro_complete'\)/);
  assert.match(page, /media\.sendCommand\('takeover'\)/);
  assert.match(page, /media\.sendCommand\('unmute'\)/);
  assert.match(page, /media\.sendCommand\('mute'\)/);
  assert.match(page, /media\.operatorAudioActive/);
  assert.match(callsHooks, /HANDOFF_QUEUE_REFETCH_INTERVAL_MS = 5_000/);
  assert.match(callsHooks, /HANDOFF_QUEUE_MAX_RETRY_ATTEMPTS = 3/);
  assert.match(callsHooks, /function isPermanentHandoffQueueError/);
  assert.match(callsHooks, /refetchInterval:\s*\(query\) =>/);
  assert.match(callsHooks, /isPermanentHandoffQueueError\(query\.state\.error\)[\s\S]*\? false[\s\S]*: HANDOFF_QUEUE_REFETCH_INTERVAL_MS/);
  assert.match(callsHooks, /refetchIntervalInBackground:\s*true/);
  assert.match(callsHooks, /failureCount < HANDOFF_QUEUE_MAX_RETRY_ATTEMPTS/);
  assert.match(page, /Auto-refreshes every 5 seconds while this page is open/);
});

test('mock data is ignored outside local development', () => {
  const config = read('../src/config.ts');

  assert.match(config, /import\.meta\.env\.DEV && mockDataRequested/);
  assert.match(config, /VITE_ENABLE_MOCK_DATA is ignored outside local development/);
});

test('campaigns keep provider and channel as separate operational fields', () => {
  const types = read('../src/api/types.ts');
  const hooks = read('../src/api/hooks/useCampaigns.ts');
  const newPage = read('../src/pages/campaigns/CampaignNew.tsx');
  const details = read('../src/pages/campaigns/CampaignDetails.tsx');

  assert.match(types, /CallProvider = 'twilio' \| 'meta' \| 'fake'/);
  assert.match(types, /CallChannel = 'pstn' \| 'whatsapp' \| 'browser'/);
  assert.match(newPage, /provider:\s*form\.provider/);
  assert.match(newPage, /channel:\s*form\.channel/);
  assert.match(details, /campaign\.pace_config/);
  assert.match(hooks, /function invalidateCampaignOperatorState/);
  assert.match(hooks, /queryClient\.invalidateQueries\(\{ queryKey: campaignKeys\.lists\(\) \}\)/);
  assert.match(hooks, /queryClient\.invalidateQueries\(\{ queryKey: campaignKeys\.detail\(id\) \}\)/);
  assert.doesNotMatch(details, /useCampaignEnrollments|\/stats|\/runs/);
});

test('api keys include establishment id for tenant-scoped operations', () => {
  const service = read('../src/api/services/apiKeys.ts');
  const page = read('../src/pages/settings/SettingsApiKeys.tsx');
  const hooks = read('../src/api/hooks/useAPIKeys.ts');

  assert.match(service, /params:\s*\{\s*establishment_id: establishmentId\s*\}/);
  assert.match(service, /establishment_id: data\.establishment_id/);
  assert.match(service, /\/api-keys\/\$\{id\}\/rotate/);
  assert.match(page, /useEstablishmentId/);
  assert.match(page, /useRotateAPIKey\(establishmentId\)/);
  assert.match(page, /const \[actionError, setActionError\]/);
  assert.match(page, /role="alert"/);
  assert.match(page, /const mounted = useRef\(false\)/);
  assert.match(page, /const mutationEpoch = useRef\(0\)/);
  assert.match(page, /const establishmentIdRef = useRef\(establishmentId\)/);
  assert.match(page, /const isCurrentMutation = \(epoch: number, tenantId: string\)/);
  assert.match(page, /establishmentIdRef\.current === tenantId/);
  assert.match(page, /await revokeKey\.mutateAsync\(id\)/);
  assert.match(page, /await rotateKey\.mutateAsync\(id\)/);
  assert.match(page, /await toggleKey\.mutateAsync\(\{ id, isActive: checked \}\)/);
  assert.match(page, /if \(!isCurrentMutation\(epoch, tenantId\)\) return/);
  assert.match(hooks, /return queryClient\.invalidateQueries\(\{ queryKey: apiKeyKeys\.all \}\)/);
});

test('active calls selection follows the current active-call list', () => {
  const page = read('../src/pages/calls/CallsActive.tsx');

  assert.match(page, /const \[selectedCallId, setSelectedCallId\]/);
  assert.match(page, /activeCalls\.find\(\(call\) => call\.id === selectedCallId\)/);
  assert.match(page, /activeCalls\.some\(\(call\) => call\.id === selectedCallId\)/);
  assert.match(page, /setSelectedCallId\(null\)/);
  assert.match(page, /setSelectedCallId\(activeCalls\[0\]\.id\)/);
  assert.doesNotMatch(page, /const \[selectedCall, setSelectedCall\]/);
});

test('reports use operational analytics and calls csv export endpoints', () => {
  const service = read('../src/api/services/reports.ts');
  const analytics = read('../src/pages/reports/ReportsAnalytics.tsx');
  const exportPage = read('../src/pages/reports/ReportsExport.tsx');

  assert.match(service, /\/reports\/operational/);
  assert.match(service, /\/reports\/calls\.csv/);
  assert.match(analytics, /useOperationalReport/);
  assert.match(exportPage, /exportCallsCsv/);
  assert.doesNotMatch(service + analytics + exportPage, /\/reports\/(call-volume|export|templates|sentiment|costs|performance)/);
});

test('leads use tenant-scoped backend contract and no unsupported endpoints', () => {
  const service = read('../src/api/services/leads.ts');
  const hooks = read('../src/api/hooks/useLeads.ts');
  const queue = read('../src/pages/leads/LeadsQueue.tsx');
  const importer = read('../src/pages/leads/LeadsImport.tsx');
  const types = read('../src/api/types.ts');

  assert.match(service, /establishment_id:\s*establishmentId/);
  assert.match(service, /const activeFilters = filters \?\? \{\}/);
  assert.match(service, /if \(activeFilters\.limit !== undefined\) result\.limit = activeFilters\.limit/);
  assert.match(service, /if \(activeFilters\.offset !== undefined\) result\.offset = activeFilters\.offset/);
  assert.match(hooks, /useEstablishmentId/);
  assert.match(hooks, /enabled:\s*!!establishmentId/);
  assert.match(queue, /const PAGE_SIZE = 100/);
  assert.match(queue, /limit:\s*PAGE_SIZE/);
  assert.match(queue, /offset,/);
  assert.match(queue, /lead\.phone_e164/);
  assert.match(importer, /targetField = 'phone_e164'/);
  assert.match(importer, /new File\(\[csv\], file\.name, \{ type: 'text\/csv' \}\)/);
  assert.match(types, /LeadStatus =\s*\n\s*\| 'new'\n\s*\| 'contacted'\n\s*\| 'qualified'\n\s*\| 'converted'\n\s*\| 'not_interested'\n\s*\| 'invalid'\n\s*\| 'do_not_call'/);
  assert.doesNotMatch(service + hooks + queue + importer, /by-status|bulk-delete|\/tags|\/leads\/\$\{id\}\/calls|phone_number|lead\.tags|selectedLead\.tags|contact_attempts/);
});

test('agents use supported version publish and rollback routes', () => {
  const service = read('../src/api/services/agents.ts');
  const hooks = read('../src/api/hooks/useAgents.ts');
  const configPage = read('../src/pages/agents/AgentConfig.tsx');

  assert.match(service, /\/establishments\/\$\{establishmentId\}\/agents/);
  assert.match(service, /\/agents\/\$\{agentId\}\/versions\/\$\{versionId\}\/publish/);
  assert.match(service, /\/agents\/\$\{agentId\}\/versions\/\$\{versionId\}\/rollback/);
  assert.match(hooks, /usePublishAgentVersion/);
  assert.match(hooks, /useRollbackAgentVersion/);
  assert.match(configPage, /useAgentVersions\(id\)/);
  assert.match(configPage, /version\.id === agent\?\.active_version_id/);
  assert.doesNotMatch(service + hooks + configPage, /\/activate|\/deploy|deployments|useDeployAgent|useSetActiveVersion|getVersion|agentsApi\.delete|useDeleteAgent|active_version\b|system_prompt|llm_model|voice_id|version_number/);
});
