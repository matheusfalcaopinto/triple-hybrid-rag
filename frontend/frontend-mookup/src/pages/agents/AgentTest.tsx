import { FormEvent, useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Mic, ShieldCheck } from 'lucide-react';
import { useAgent } from '../../api/hooks/useAgents';
import {
  useCreateSimulation,
  useCreateSimulationTurn,
  useCreateSimulationVoiceTicket,
} from '../../api/hooks/useSimulations';
import { useAuth } from '../../contexts/AuthContext';
import { useWebRTCSignaling } from '../../api/hooks/useWebRTCSignaling';
import {
  buildSimulationVoiceWebSocketUrl,
  simulationsApi,
  type SimulationResponse,
  type SimulationTurnResponse,
  type SimulationVoiceTicketResponse,
} from '../../api/services/simulations';
import {
  clearAllSimulationRecovery,
  createOperationId,
  readSimulationRecovery,
  simulationRecoveryScope,
  writeSimulationRecovery,
} from '../../api/simulationRecovery';
import { Badge } from '../../components/ui/badge';
import { Button } from '../../components/ui/button';
import { Textarea } from '../../components/ui/textarea';

type TranscriptMessage = {
  sender: 'Customer' | 'Agent';
  text: string;
  trace_id?: string;
};

type PendingRequests = {
  simulation: boolean;
  turn: boolean;
  voiceTicket: boolean;
};

const idlePendingRequests: PendingRequests = {
  simulation: false,
  turn: false,
  voiceTicket: false,
};

const pendingSimulationRequests = new Map<string, Promise<SimulationResponse>>();
const pendingTurnRequests = new Map<string, Promise<SimulationTurnResponse>>();
const DEFAULT_OPERATION_DEADLINE_MS = 300_000;
const DEFAULT_RECOVERY_POLL_INTERVAL_MS = 1_000;

declare global {
  interface Window {
    __SIMULATION_RECOVERY_POLL_INTERVAL_MS__?: number;
    __SIMULATION_RECOVERY_MAX_WAIT_MS__?: number;
  }
}

function pendingSimulationKey(scope: string | null, agentId: string, requestKey: string): string {
  return `${scope ?? 'anonymous'}:${agentId}:${requestKey}`;
}

function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'Unknown simulator error';
}

function isNotFoundError(error: unknown): boolean {
  if (typeof error !== 'object' || error === null) return false;
  const candidate = error as { status?: unknown; message?: unknown };
  return candidate.status === 404
    || (typeof candidate.message === 'string' && candidate.message.includes('404'));
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function configuredPollIntervalMs(): number {
  if (typeof window === 'undefined') return DEFAULT_RECOVERY_POLL_INTERVAL_MS;
  const configured = window.__SIMULATION_RECOVERY_POLL_INTERVAL_MS__;
  return typeof configured === 'number' && configured > 0
    ? configured
    : DEFAULT_RECOVERY_POLL_INTERVAL_MS;
}

function configuredTestMaxWaitMs(): number | null {
  if (typeof window === 'undefined') return null;
  const configured = window.__SIMULATION_RECOVERY_MAX_WAIT_MS__;
  return typeof configured === 'number' && configured > 0 ? configured : null;
}

function operationDeadlineAt(
  operation?: Pick<SimulationResponse | SimulationTurnResponse, 'deadline_at' | 'reserved_at'> | null
): number {
  const explicitDeadline = operation?.deadline_at ? Date.parse(operation.deadline_at) : Number.NaN;
  if (Number.isFinite(explicitDeadline)) return explicitDeadline;

  const reservedAt = operation?.reserved_at ? Date.parse(operation.reserved_at) : Number.NaN;
  if (Number.isFinite(reservedAt)) return reservedAt + DEFAULT_OPERATION_DEADLINE_MS;

  return Date.now() + DEFAULT_OPERATION_DEADLINE_MS;
}

function boundedRecoveryDeadline(
  operation: SimulationResponse | SimulationTurnResponse | null,
  testDeadline: number | null
): number {
  const serverDeadline = operationDeadlineAt(operation);
  return testDeadline ? Math.min(serverDeadline, testDeadline) : serverDeadline;
}

function isTerminalBlock(
  operation?: SimulationResponse | SimulationTurnResponse | null
): boolean {
  return operation?.operation_status === 'uncertain'
    || operation?.operation_status === 'failed'
    || operation?.execution_state === 'blocked'
    || operation?.execution_state === 'unavailable'
    || operation?.execution_state === 'legacy';
}

function blocksSimulationSubmit(
  operation?: SimulationResponse | SimulationTurnResponse | null
): boolean {
  return operation?.operation_status === 'pending'
    || operation?.can_submit === false
    || isTerminalBlock(operation);
}

function turnStorageKey(simulationId: string): string {
  return simulationId;
}

function transcriptFromTurns(turns: SimulationTurnResponse[]): TranscriptMessage[] {
  return turns.flatMap((turn) => {
    const transcript: TranscriptMessage[] = [];
    if (turn.input_text) transcript.push({ sender: 'Customer', text: turn.input_text });
    if (turn.response_text) {
      transcript.push({ sender: 'Agent', text: turn.response_text, trace_id: turn.trace_id });
    }
    return transcript;
  });
}

const AgentTest = () => {
  const { id = '' } = useParams();
  const { data: agent, isLoading, isError } = useAgent(id);
  const createSimulation = useCreateSimulation();
  const createTurn = useCreateSimulationTurn();
  const createVoiceTicket = useCreateSimulationVoiceTicket();
  const { user, currentEstablishment } = useAuth();
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [voiceTicket, setVoiceTicket] = useState<SimulationVoiceTicketResponse | null>(null);
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<TranscriptMessage[]>([]);
  const [pendingRequests, setPendingRequests] = useState<PendingRequests>(idlePendingRequests);
  const [requestError, setRequestError] = useState<string | null>(null);
  const [simulatorBlocked, setSimulatorBlocked] = useState(false);
  const voice = useWebRTCSignaling();
  const routeEpoch = useRef(0);
  const activeAgentId = useRef(id);
  const simulationRef = useRef<SimulationResponse | null>(null);
  const pendingSimulationRef = useRef<{
    agentId: string;
    promise: Promise<SimulationResponse>;
  } | null>(null);
  const lastPrincipalRef = useRef<string | null>(null);

  useEffect(() => {
    routeEpoch.current += 1;
    activeAgentId.current = id;
    simulationRef.current = null;
    pendingSimulationRef.current = null;
    setSimulation(null);
    setVoiceTicket(null);
    setInput('');
    setMessages([]);
    setPendingRequests(idlePendingRequests);
    setRequestError(null);
    setSimulatorBlocked(false);
    voice.stop();
    return () => {
      routeEpoch.current += 1;
      activeAgentId.current = '';
      pendingSimulationRef.current = null;
      voice.stop();
    };
  }, [id, voice.stop]);

  const isCurrentRoute = useCallback((agentId: string, epoch: number) => {
    return activeAgentId.current === agentId && routeEpoch.current === epoch;
  }, []);

  const commitSimulation = useCallback((created: SimulationResponse | null) => {
    simulationRef.current = created;
    setSimulation(created);
  }, []);

  const setPendingRequest = useCallback((key: keyof PendingRequests, value: boolean) => {
    setPendingRequests((current) => ({ ...current, [key]: value }));
  }, []);

  const loadHistory = useCallback(async (agentId: string, recovered: SimulationResponse) => {
    const items: SimulationTurnResponse[] = [];
    let cursor: string | undefined;
    for (let page = 0; page < 20; page += 1) {
      const history = await simulationsApi.history(agentId, recovered.simulation_id, {
        limit: 100,
        cursor,
      });
      items.push(...history.items);
      if (!history.next_cursor) break;
      cursor = history.next_cursor;
    }
    setMessages(transcriptFromTurns(items));
  }, []);

  const pollSimulationByRequestKey = useCallback(async (
    agentId: string,
    requestKey: string
  ): Promise<SimulationResponse> => {
    const testMaxWaitMs = configuredTestMaxWaitMs();
    const testDeadline = testMaxWaitMs ? Date.now() + testMaxWaitMs : null;
    let deadline = Date.now() + DEFAULT_OPERATION_DEADLINE_MS;
    let last: SimulationResponse | null = null;
    while (Date.now() <= deadline) {
      last = await simulationsApi.findByRequestKey(agentId, requestKey);
      deadline = boundedRecoveryDeadline(last, testDeadline);
      if (last.operation_status !== 'pending') return last;
      await sleep(Math.min(configuredPollIntervalMs(), Math.max(0, deadline - Date.now())));
    }
    return last ?? simulationsApi.findByRequestKey(agentId, requestKey);
  }, []);

  const pollTurnByRequestKey = useCallback(async (
    simulationId: string,
    turnKey: string
  ): Promise<SimulationTurnResponse> => {
    const testMaxWaitMs = configuredTestMaxWaitMs();
    const testDeadline = testMaxWaitMs ? Date.now() + testMaxWaitMs : null;
    let deadline = Date.now() + DEFAULT_OPERATION_DEADLINE_MS;
    let last: SimulationTurnResponse | null = null;
    while (Date.now() <= deadline) {
      last = await simulationsApi.findTurnByRequestKey(simulationId, turnKey);
      deadline = boundedRecoveryDeadline(last, testDeadline);
      if (last.operation_status !== 'pending') return last;
      await sleep(Math.min(configuredPollIntervalMs(), Math.max(0, deadline - Date.now())));
    }
    return last ?? simulationsApi.findTurnByRequestKey(simulationId, turnKey);
  }, []);

  const recoverPendingTurn = useCallback(async (
    scope: string,
    agentId: string,
    recovered: SimulationResponse
  ) => {
    const record = readSimulationRecovery(scope);
    const storageKey = turnStorageKey(recovered.simulation_id);
    const turnKey = record.pendingTurnKeys[storageKey];
    if (!turnKey) return;
    try {
      const turn = await pollTurnByRequestKey(recovered.simulation_id, turnKey);
      await loadHistory(agentId, recovered);
      if (turn.operation_status !== 'pending') {
        const latest = readSimulationRecovery(scope);
        const { [storageKey]: _removed, ...remainingTurnKeys } = latest.pendingTurnKeys;
        writeSimulationRecovery(scope, { ...latest, pendingTurnKeys: remainingTurnKeys });
      }
      if (blocksSimulationSubmit(turn)) {
        setSimulatorBlocked(true);
        setRequestError(turn.error_code ?? `Simulation turn ${turn.operation_status}`);
      }
    } catch (error) {
      if (isNotFoundError(error)) {
        setRequestError('Stored simulation turn request was not found; start a new simulation explicitly.');
      } else {
        setSimulatorBlocked(true);
        setRequestError(getErrorMessage(error));
      }
    }
  }, [loadHistory, pollTurnByRequestKey]);

  useEffect(() => {
    const principalId = user?.id ?? null;
    if (lastPrincipalRef.current && lastPrincipalRef.current !== principalId) {
      clearAllSimulationRecovery();
    }
    lastPrincipalRef.current = principalId;
  }, [user?.id]);

  useEffect(() => {
    if (!id || !user?.id || !currentEstablishment?.establishment_id) return;
    const agentId = id;
    const epoch = routeEpoch.current;
    let cancelled = false;

    void (async () => {
      const scope = await simulationRecoveryScope(user.id, currentEstablishment.establishment_id);
      if (cancelled || !isCurrentRoute(agentId, epoch)) return;
      const record = readSimulationRecovery(scope);
      const simulationId = record.simulationIds[agentId];
      const requestKey = record.createKeys[agentId];
      try {
        let recovered: SimulationResponse | null = null;
        if (simulationId) {
          recovered = await simulationsApi.get(agentId, simulationId);
        } else if (requestKey) {
          const pending = pendingSimulationRequests.get(
            pendingSimulationKey(scope, agentId, requestKey)
          );
          if (pending) {
            try {
              recovered = await pending;
            } catch {
              recovered = await pollSimulationByRequestKey(agentId, requestKey);
            }
          } else {
            recovered = await pollSimulationByRequestKey(agentId, requestKey);
          }
        }
        if (!recovered || cancelled || !isCurrentRoute(agentId, epoch)) return;
        commitSimulation(recovered);
        setSimulatorBlocked(blocksSimulationSubmit(recovered));
        await loadHistory(agentId, recovered);
        await recoverPendingTurn(scope, agentId, recovered);
        writeSimulationRecovery(scope, {
          ...record,
          simulationIds: { ...record.simulationIds, [agentId]: recovered.simulation_id },
        });
      } catch (error) {
        if (!cancelled && (requestKey || simulationId) && isCurrentRoute(agentId, epoch)) {
          if (isNotFoundError(error)) {
            setRequestError('Stored simulation request was not found; start a new simulation explicitly.');
          } else {
            setSimulatorBlocked(true);
            setRequestError(getErrorMessage(error));
          }
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    commitSimulation,
    currentEstablishment?.establishment_id,
    id,
    isCurrentRoute,
    loadHistory,
    pollSimulationByRequestKey,
    recoverPendingTurn,
    user?.id,
  ]);

  const ensureSimulation = useCallback(async (agentId: string, epoch: number) => {
    const existing = simulationRef.current;
    if (existing?.agent_id === agentId) return existing;

    const pending = pendingSimulationRef.current;
    if (pending?.agentId === agentId) {
      const created = await pending.promise;
      return isCurrentRoute(agentId, epoch) ? created : null;
    }

    setRequestError(null);
    setPendingRequest('simulation', true);
    const scope = user?.id && currentEstablishment?.establishment_id
      ? await simulationRecoveryScope(user.id, currentEstablishment.establishment_id)
      : null;
    const record = scope ? readSimulationRecovery(scope) : null;
    let requestKey = record?.createKeys[agentId];
    if (scope && record?.simulationIds[agentId]) {
      let recovered: SimulationResponse;
      try {
        recovered = await simulationsApi.get(agentId, record.simulationIds[agentId]);
      } catch (error) {
        if (isNotFoundError(error)) {
          throw new Error('Stored simulation request was not found; start a new simulation explicitly.');
        }
        throw error;
      }
      if (isCurrentRoute(agentId, epoch)) commitSimulation(recovered);
      if (isCurrentRoute(agentId, epoch)) setSimulatorBlocked(blocksSimulationSubmit(recovered));
      return recovered;
    }
    if (scope && requestKey) {
      let recovered: SimulationResponse;
      try {
        recovered = await pollSimulationByRequestKey(agentId, requestKey);
      } catch (error) {
        if (isNotFoundError(error)) {
          throw new Error('Stored simulation request was not found; start a new simulation explicitly.');
        }
        throw error;
      }
      writeSimulationRecovery(scope, {
        ...readSimulationRecovery(scope),
        simulationIds: {
          ...readSimulationRecovery(scope).simulationIds,
          [agentId]: recovered.simulation_id,
        },
      });
      if (isCurrentRoute(agentId, epoch)) commitSimulation(recovered);
      if (isCurrentRoute(agentId, epoch)) setSimulatorBlocked(blocksSimulationSubmit(recovered));
      return recovered;
    }
    requestKey = requestKey ?? createOperationId();
    if (scope) {
      writeSimulationRecovery(scope, {
        ...(record ?? readSimulationRecovery(scope)),
        createKeys: { ...(record?.createKeys ?? {}), [agentId]: requestKey },
      });
    }
    const pendingKey = pendingSimulationKey(scope, agentId, requestKey);
    const existingPromise = pendingSimulationRequests.get(pendingKey);
    const promise = existingPromise ?? createSimulation.mutateAsync({
      agentId,
      data: {
        client_request_key: requestKey,
        provider_mode: 'fake',
        allow_live_provider: false,
        metadata: { source: 'frontend-simulator' },
      },
    });
    if (!existingPromise) pendingSimulationRequests.set(pendingKey, promise);
    pendingSimulationRef.current = { agentId, promise };
    try {
      const created = await promise;
      if (scope) {
        const latest = readSimulationRecovery(scope);
        writeSimulationRecovery(scope, {
          ...latest,
          createKeys: { ...latest.createKeys, [agentId]: requestKey },
          simulationIds: { ...latest.simulationIds, [agentId]: created.simulation_id },
        });
      }
      if (!isCurrentRoute(agentId, epoch)) return null;
      commitSimulation(created);
      setSimulatorBlocked(blocksSimulationSubmit(created));
      return created;
    } catch (error) {
      if (isCurrentRoute(agentId, epoch)) setRequestError(getErrorMessage(error));
      throw error;
    } finally {
      if (pendingSimulationRef.current?.promise === promise) {
        pendingSimulationRef.current = null;
      }
      pendingSimulationRequests.delete(pendingKey);
      if (isCurrentRoute(agentId, epoch)) setPendingRequest('simulation', false);
    }
  }, [
    commitSimulation,
    createSimulation,
    currentEstablishment?.establishment_id,
    isCurrentRoute,
    pollSimulationByRequestKey,
    setPendingRequest,
    user?.id,
  ]);

  const startNewSimulation = useCallback(async () => {
    if (!id) return;
    routeEpoch.current += 1;
    activeAgentId.current = id;
    if (user?.id && currentEstablishment?.establishment_id) {
      const scope = await simulationRecoveryScope(user.id, currentEstablishment.establishment_id);
      const record = readSimulationRecovery(scope);
      const currentSimulationId = record.simulationIds[id];
      const currentCreateKey = record.createKeys[id];
      const { [id]: _removedCreate, ...createKeys } = record.createKeys;
      const { [id]: _removedSimulation, ...simulationIds } = record.simulationIds;
      const pendingTurnKeys = { ...record.pendingTurnKeys };
      const retiredCreateKeys = { ...record.retiredCreateKeys };
      if (currentCreateKey) {
        retiredCreateKeys[id] = [...(retiredCreateKeys[id] ?? []), currentCreateKey];
      }
      const retiredSimulationIds = { ...record.retiredSimulationIds };
      if (currentSimulationId) {
        retiredSimulationIds[id] = [...(retiredSimulationIds[id] ?? []), currentSimulationId];
      }
      writeSimulationRecovery(scope, {
        createKeys,
        simulationIds,
        pendingTurnKeys,
        retiredCreateKeys,
        retiredSimulationIds,
      });
    }
    pendingSimulationRef.current = null;
    commitSimulation(null);
    setVoiceTicket(null);
    setMessages([]);
    setPendingRequests(idlePendingRequests);
    setRequestError(null);
    setSimulatorBlocked(false);
  }, [commitSimulation, currentEstablishment?.establishment_id, id, user?.id]);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const text = input.trim();
    if (!id || !text) return;
    const agentId = id;
    const epoch = routeEpoch.current;
    let pendingTurnKeyToClear: string | null = null;

    setMessages((current) => [...current, { sender: 'Customer', text }]);
    setInput('');
    try {
      const activeSimulation = await ensureSimulation(agentId, epoch);
      if (!activeSimulation || !isCurrentRoute(agentId, epoch)) return;
      setRequestError(null);
      setPendingRequest('turn', true);
      const turnKey = createOperationId();
      const scope = user?.id && currentEstablishment?.establishment_id
        ? await simulationRecoveryScope(user.id, currentEstablishment.establishment_id)
        : null;
      const storageKey = turnStorageKey(activeSimulation.simulation_id);
      if (scope) {
        const record = readSimulationRecovery(scope);
        writeSimulationRecovery(scope, {
          ...record,
          pendingTurnKeys: { ...record.pendingTurnKeys, [storageKey]: turnKey },
        });
      }
      const pendingKey = `${activeSimulation.simulation_id}:${turnKey}`;
      pendingTurnKeyToClear = pendingKey;
      const existingPromise = pendingTurnRequests.get(pendingKey);
      const promise = existingPromise ?? createTurn.mutateAsync({
        simulationId: activeSimulation.simulation_id,
        client_turn_key: turnKey,
        message: text,
      });
      if (!existingPromise) pendingTurnRequests.set(pendingKey, promise);
      const result = await promise;
      if (!isCurrentRoute(agentId, epoch)) return;
      if (scope && result.operation_status !== 'pending') {
        const record = readSimulationRecovery(scope);
        const { [storageKey]: _removed, ...pendingTurnKeys } = record.pendingTurnKeys;
        writeSimulationRecovery(scope, { ...record, pendingTurnKeys });
      }
      if (result.operation_status && result.operation_status !== 'succeeded') {
        if (blocksSimulationSubmit(result)) setSimulatorBlocked(true);
        setInput((current) => current.length > 0 ? current : text);
        setRequestError(result.error_code ?? `Simulation turn ${result.operation_status}`);
        return;
      }
      if (result.response_text) {
        setMessages((current) => [
          ...current,
          { sender: 'Agent', text: result.response_text ?? '', trace_id: result.trace_id },
        ]);
      }
    } catch (error) {
      if (isCurrentRoute(agentId, epoch)) {
        setInput((current) => current.length > 0 ? current : text);
        setRequestError(getErrorMessage(error));
      }
    } finally {
      if (pendingTurnKeyToClear) pendingTurnRequests.delete(pendingTurnKeyToClear);
      if (isCurrentRoute(agentId, epoch)) setPendingRequest('turn', false);
    }
  };

  const requestVoiceTicket = async () => {
    const agentId = id;
    const epoch = routeEpoch.current;
    try {
      await new Promise((resolve) => setTimeout(resolve, 0));
      const activeSimulation = await ensureSimulation(agentId, epoch);
      if (!activeSimulation || !isCurrentRoute(agentId, epoch)) return;
      setRequestError(null);
      setPendingRequest('voiceTicket', true);
      const ticket = await createVoiceTicket.mutateAsync(activeSimulation.simulation_id);
      if (isCurrentRoute(agentId, epoch)) setVoiceTicket(ticket);
    } catch (error) {
      if (isCurrentRoute(agentId, epoch)) setRequestError(getErrorMessage(error));
    } finally {
      if (isCurrentRoute(agentId, epoch)) setPendingRequest('voiceTicket', false);
    }
  };

  if (isLoading) {
    return (
      <div className="section">
        <div className="card">Loading agent simulator...</div>
      </div>
    );
  }

  if (isError || !agent) {
    return (
      <div className="section">
        <div className="card" style={{ color: 'var(--error)' }}>
          Unable to load this agent. The simulator cannot run without the backend agent record.
        </div>
      </div>
    );
  }

  const wsUrl = buildSimulationVoiceWebSocketUrl(voiceTicket?.signaling_url, voiceTicket?.ticket);
  const submitDisabled = pendingRequests.simulation
    || pendingRequests.turn
    || simulatorBlocked
    || !input.trim();
  return (
    <div className="section">
      <form className="card" style={{ display: 'grid', gap: 16 }} onSubmit={handleSubmit}>
        <div className="section-title">
          <div>
            <h2>Simulation</h2>
            <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>{agent.name}</p>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <Badge variant="outline">
              <ShieldCheck size={12} />
              provider_mode=fake
            </Badge>
            <Button asChild variant="outline" type="button">
              <Link to={`/agents/${id}/config`}>Back to config</Link>
            </Button>
            <Button variant="outline" type="button" onClick={startNewSimulation}>
              New simulation
            </Button>
          </div>
        </div>

        <div className="card" style={{ borderRadius: 12 }}>
          <strong>Live provider mode is disabled from this screen.</strong>
          <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>
            Text turns use `/agents/{'{id}'}/simulations` and `/simulations/{'{simulation_id}'}/turns`.
            Browser voice only requests a real signaling ticket from `/voice-ticket`.
          </p>
          {simulation && (
            <p style={{ margin: '8px 0 0', color: 'var(--muted)' }}>
              Simulation {simulation.simulation_id} · call {simulation.call_id} · {simulation.status}
            </p>
          )}
        </div>

        <div className="transcript">
          {messages.length === 0 ? (
            <p style={{ color: 'var(--muted)' }}>
              Send a text turn to create a fake-provider simulation pinned to the active agent version.
            </p>
          ) : (
            messages.map((message, index) => (
              <div
                key={`${message.sender}-${index}`}
                style={{
                  alignSelf: message.sender === 'Agent' ? 'flex-end' : 'flex-start',
                  background:
                    message.sender === 'Agent'
                      ? 'rgba(99,102,241,0.18)'
                      : 'rgba(148,163,184,0.12)',
                  padding: '12px 16px',
                  borderRadius:
                    message.sender === 'Agent' ? '16px 16px 4px 16px' : '16px 16px 16px 4px',
                  maxWidth: '80%',
                }}
              >
                <strong style={{ display: 'block', fontSize: 12, color: 'var(--muted)' }}>
                  {message.sender}
                  {message.trace_id ? ` · ${message.trace_id.slice(0, 18)}` : ''}
                </strong>
                {message.text}
              </div>
            ))
          )}
        </div>

        <Textarea
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Type a customer message"
          style={{ minHeight: 80 }}
        />
        {requestError && (
          <div className="card" style={{ color: 'var(--error)', borderRadius: 12 }}>
            Simulator request failed: {requestError}
          </div>
        )}
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <Button
            type="submit"
            disabled={submitDisabled}
          >
            {pendingRequests.turn ? 'Sending...' : 'Send text turn'}
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={requestVoiceTicket}
            disabled={pendingRequests.voiceTicket || simulatorBlocked}
          >
            <Mic size={14} />
            {pendingRequests.voiceTicket ? 'Requesting...' : 'Request browser voice ticket'}
          </Button>
        </div>

        {voiceTicket && (
          <div className="card" style={{ borderRadius: 12, display: 'grid', gap: 10 }}>
            <h3 style={{ margin: 0 }}>Browser voice session</h3>
            <div className="grid-2">
              <div>
                <small>Media session</small>
                <strong>{voiceTicket.media_session_id || 'not returned'}</strong>
              </div>
              <div>
                <small>Expires</small>
                <strong>{voiceTicket.expires_at}</strong>
              </div>
            </div>
            <div>
              <small>WebSocket</small>
              <code style={{ display: 'block', wordBreak: 'break-all' }}>
                {wsUrl || 'signaling URL or ticket was not returned'}
              </code>
            </div>
            <div style={{ display: 'grid', gap: 8 }}>
              <small>Remote audio</small>
              <audio ref={voice.remoteAudioRef} autoPlay playsInline controls />
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <Button
                  type="button"
                  onClick={() => wsUrl && voice.start({ wsUrl, turn: voiceTicket.turn })}
                  disabled={!wsUrl || voice.status === 'connecting' || voice.status === 'negotiating'}
                >
                  Start browser voice
                </Button>
                <Button type="button" variant="outline" onClick={voice.stop}>
                  End session
                </Button>
                <Badge variant={voice.status === 'error' ? 'destructive' : 'outline'}>
                  {voice.status}
                </Badge>
              </div>
              {voice.error && (
                <div style={{ color: 'var(--error)' }}>Browser voice failed: {voice.error}</div>
              )}
            </div>
          </div>
        )}
      </form>
    </div>
  );
};

export default AgentTest;
