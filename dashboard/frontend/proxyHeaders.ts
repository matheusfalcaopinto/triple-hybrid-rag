import type { IncomingMessage } from 'node:http';

const STANDARD_HOP_BY_HOP_RESPONSE_HEADERS = [
  'connection',
  'keep-alive',
  'proxy-connection',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
] as const;

function connectionHeaderTokens(connectionHeader: IncomingMessage['headers']['connection']): string[] {
  const values = Array.isArray(connectionHeader) ? connectionHeader : [connectionHeader];
  return values
    .filter((value): value is string => typeof value === 'string')
    .flatMap((value) => value.split(','))
    .map((value) => value.trim().toLowerCase())
    .filter(Boolean);
}

function deleteHeaderCaseInsensitive(
  headers: IncomingMessage['headers'],
  headerName: string,
): void {
  const normalizedHeaderName = headerName.toLowerCase();
  for (const existingHeaderName of Object.keys(headers)) {
    if (existingHeaderName.toLowerCase() === normalizedHeaderName) {
      delete headers[existingHeaderName];
    }
  }
}

export function stripHopByHopResponseHeaders(proxyRes: IncomingMessage): void {
  const connectionNamedHeaders = connectionHeaderTokens(proxyRes.headers.connection);
  for (const header of [
    ...STANDARD_HOP_BY_HOP_RESPONSE_HEADERS,
    ...connectionNamedHeaders,
  ]) {
    deleteHeaderCaseInsensitive(proxyRes.headers, header);
  }
}
