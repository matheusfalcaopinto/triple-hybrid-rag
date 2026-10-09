const STORAGE_PREFIX = 'opencall.simulationRecovery.';

export type SimulationRecoveryRecord = {
  createKeys: Record<string, string>;
  simulationIds: Record<string, string>;
  pendingTurnKeys: Record<string, string>;
  retiredCreateKeys: Record<string, string[]>;
  retiredSimulationIds: Record<string, string[]>;
};

const emptyRecord = (): SimulationRecoveryRecord => ({
  createKeys: {},
  simulationIds: {},
  pendingTurnKeys: {},
  retiredCreateKeys: {},
  retiredSimulationIds: {},
});

export function createOperationId(): string {
  if (crypto.randomUUID) return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export async function simulationRecoveryScope(
  principalId: string,
  establishmentId: string
): Promise<string> {
  const material = new TextEncoder().encode(`${principalId}:${establishmentId}`);
  const digest = await crypto.subtle.digest('SHA-256', material);
  return STORAGE_PREFIX + Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, '0')
  ).join('');
}

export function readSimulationRecovery(scope: string): SimulationRecoveryRecord {
  try {
    const raw = sessionStorage.getItem(scope);
    if (!raw) return emptyRecord();
    const parsed = JSON.parse(raw) as Partial<SimulationRecoveryRecord>;
    return {
      createKeys: parsed.createKeys ?? {},
      simulationIds: parsed.simulationIds ?? {},
      pendingTurnKeys: parsed.pendingTurnKeys ?? {},
      retiredCreateKeys: parsed.retiredCreateKeys ?? {},
      retiredSimulationIds: parsed.retiredSimulationIds ?? {},
    };
  } catch {
    return emptyRecord();
  }
}

export function writeSimulationRecovery(scope: string, record: SimulationRecoveryRecord): void {
  sessionStorage.setItem(scope, JSON.stringify(record));
}

export function clearAllSimulationRecovery(): void {
  for (let index = sessionStorage.length - 1; index >= 0; index -= 1) {
    const key = sessionStorage.key(index);
    if (key?.startsWith(STORAGE_PREFIX)) sessionStorage.removeItem(key);
  }
}
