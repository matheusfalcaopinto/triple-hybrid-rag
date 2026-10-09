import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';

const source = readFileSync(new URL('../src/api/hooks/useSSE.ts', import.meta.url), 'utf8');

test('EventSource URL is built only with the opaque SSE ticket', () => {
  assert.match(source, /params\.set\('ticket', ticket\)/);
  assert.match(source, /new EventSource\(buildUrl\(issuedTicket\.ticket\)\)/);
  assert.doesNotMatch(
    source,
    /params\.set\('(access_token|jwt|authorization|bearer)',/i,
  );
});

test('SSE ticket is requested through the authenticated API client before EventSource opens', () => {
  assert.match(source, /apiClient\.post<EventStreamTicket>\(\s*'\/events\/tickets',\s*\{ channels: ticketChannels \},/);
  assert.doesNotMatch(source, /new EventSource\([^)]*(localStorage|accessToken|jwt|bearer)/i);
});

test('SSE ticket request is scoped to the selected establishment', () => {
  assert.match(source, /const \{ currentEstablishment \} = useAuth\(\)/);
  assert.match(source, /const establishmentId = currentEstablishment\?\.establishment_id \?\? null/);
  assert.match(source, /params: \{ establishment_id: establishmentId \}/);
  assert.match(source, /!establishmentId[\s\S]*setStatus\('disconnected'\)/);
});

test('channels use semantic dependencies instead of render-time array identity', () => {
  assert.match(source, /function normalizeChannels\(channels: SSEChannel\[\]\): SSEChannel\[\]/);
  assert.match(source, /const channelKey = normalizeChannels\(channels\)\.join\(',\'\)/);
  assert.match(source, /const ticketChannels = useMemo\([\s\S]*\[channelKey\]/);
  assert.doesNotMatch(source, /useCallback\([\s\S]{0,200}\}, \[channels\]\)/);
});

test('event callbacks are ref-backed and do not force reconnects', () => {
  assert.match(source, /const callbacksRef = useRef<EventCallbacks>\(\{\}\)/);
  assert.match(source, /callbacksRef\.current = \{/);
  assert.match(source, /const callbacks = callbacksRef\.current/);
  assert.match(source, /const connect = useCallback[\s\S]*\}, \[buildUrl, enabled, establishmentId, handleEvent, queryClient, requestTicket, ticketChannels\]\)/);
  assert.match(source, /const handleEvent = useCallback[\s\S]*\},\s*\[establishmentId, queryClient\]\s*\)/);
});

test('stale async connection attempts cannot install or reconnect old EventSources', () => {
  assert.match(source, /connectionAttemptRef\.current = attemptId/);
  assert.match(source, /connectionAttemptRef\.current !== attemptId[\s\S]*return/);
  assert.match(source, /eventSourceRef\.current !== eventSource[\s\S]*return/);
  assert.match(source, /reconnectTimeoutRef\.current = null/);
});

test('terminal call events refresh dashboard metrics and active KPI queries', () => {
  const terminalCallBlock = source.match(/case 'call\.ended':[\s\S]*?break;/)?.[0] ?? '';
  assert.match(terminalCallBlock, /case 'call\.completed':/);
  assert.match(terminalCallBlock, /case 'call\.failed':/);
  assert.match(terminalCallBlock, /invalidateCallQueriesForEstablishment\(/);
  assert.match(terminalCallBlock, /invalidateDashboardQueriesForEstablishment\(/);
});

test('initial ticket failures retry only for transient errors with bounded stale-attempt guards', () => {
  assert.match(source, /ApiError/);
  assert.match(source, /MAX_TICKET_RETRY_ATTEMPTS/);
  assert.match(source, /scheduleTicketRetry/);
  assert.match(source, /error\.status === 408[\s\S]*error\.status === 429[\s\S]*error\.status >= 500/);
  assert.doesNotMatch(source, /error\.status !== 401[\s\S]*error\.status !== 403/);
  assert.match(source, /connectionAttemptRef\.current === attemptId[\s\S]*establishmentId[\s\S]*void connect\(\)/);
});

test('SSE reconnect open reconciles selected tenant query families', () => {
  assert.match(source, /function reconcileConnectedQueries\(/);
  assert.match(source, /callQueryMatchesEstablishment\(query\.queryKey, query\.state\.data, establishmentId/);
  assert.match(source, /queryKey\[3\] === establishmentId/);
  assert.match(source, /queryKey\[4\] === establishmentId/);
  assert.match(source, /reconcileConnectedQueries\(queryClient, ticketChannels, establishmentId\)/);
  assert.match(source, /dashboardQueryMatchesEstablishment\(query\.queryKey, establishmentId\)/);
  assert.match(source, /agentQueryMatchesEstablishment\(query\.queryKey, query\.state\.data, establishmentId\)/);
  assert.match(source, /dashboardKeys\.agentUtilization\(\), exact: true/);
});

test('SSE invalidation replays active initial reads after their old in-flight response settles', () => {
  assert.match(source, /function invalidateQueriesWithInitialFetchReplay\(/);
  assert.match(source, /queryClient\s*\.getQueryCache\(\)\s*\.findAll\(\{ predicate \}\)/);
  assert.match(source, /query\.state\.fetchStatus === 'fetching' && query\.state\.data === undefined/);
  assert.match(source, /const promise = query\.promise/);
  assert.match(source, /void queryClient\.invalidateQueries\(\{ predicate \}\)/);
  assert.match(source, /void target\.promise\.then\(/);
  assert.match(source, /function replayQueryIfStillActiveAndMatched\(/);
  assert.match(source, /queryClient\.getQueryCache\(\)\.find\(\{ queryKey, exact: true \}\)/);
  assert.match(source, /query !== originalQuery/);
  assert.match(source, /query\.state\.fetchStatus !== 'idle'/);
  assert.match(source, /!query\.isActive\(\)/);
  assert.match(source, /!predicate\(query\)/);
  assert.match(source, /queryClient\.refetchQueries\(\{ queryKey, exact: true, type: 'active' \}\)/);
});

test('handoff lifecycle SSE events refresh call and handoff state', () => {
  const handoffBlock = source.match(/case 'call\.handoff':[\s\S]*?break;/)?.[0] ?? '';
  assert.match(handoffBlock, /case 'call\.handoff\.requested':/);
  assert.match(handoffBlock, /case 'call\.handoff\.claimed':/);
  assert.match(handoffBlock, /case 'call\.handoff\.declined':/);
  assert.match(handoffBlock, /case 'call\.handoff\.cancelled':/);
  assert.match(handoffBlock, /case 'call\.handoff\.fallback\.scheduled':/);
  assert.match(handoffBlock, /case 'call\.handoff\.fallback\.retry':/);
  assert.match(handoffBlock, /invalidateCallQueriesForEstablishment\(/);
});
