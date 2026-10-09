import { useMutation } from '@tanstack/react-query';
import { simulationsApi } from '../services/simulations';
import type { SimulationCreateRequest, SimulationToolInvocation } from '../services/simulations';

export const simulationKeys = {
  all: ['simulations'] as const,
  agent: (agentId: string) => [...simulationKeys.all, 'agent', agentId] as const,
  detail: (simulationId: string) => [...simulationKeys.all, 'detail', simulationId] as const,
};

export function useCreateSimulation() {
  return useMutation({
    mutationFn: ({
      agentId,
      data,
    }: {
      agentId: string;
      data: SimulationCreateRequest;
    }) => simulationsApi.create(agentId, data),
  });
}

export function useCreateSimulationTurn() {
  return useMutation({
    mutationFn: ({
      simulationId,
      client_turn_key,
      message,
      tool_invocations,
    }: {
      simulationId: string;
      client_turn_key: string;
      message: string;
      tool_invocations?: SimulationToolInvocation[];
    }) => simulationsApi.createTurn(simulationId, { client_turn_key, message, tool_invocations }),
  });
}

export function useCreateSimulationVoiceTicket() {
  return useMutation({
    mutationFn: (simulationId: string) => simulationsApi.createVoiceTicket(simulationId),
  });
}
