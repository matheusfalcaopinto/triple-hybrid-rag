import type { IncomingMessage } from 'node:http';
import type https from 'node:https';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

import { stripHopByHopResponseHeaders } from '../proxyHeaders';
import { buildDashboardProxyTlsOptions } from '../proxyTls';

const tempDirs: string[] = [];
const agents: https.Agent[] = [];

function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'thr-vite-proxy-ca-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const agent of agents.splice(0)) {
    agent.destroy();
  }
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

const validCa = `-----BEGIN CERTIFICATE-----
MIIDDTCCAfWgAwIBAgIURsA9bxfmbsEr8rJrEiTgyqcO3HIwDQYJKoZIhvcNAQEL
BQAwFjEUMBIGA1UEAwwLdGhyLXRlc3QtY2EwHhcNMjYwOTE1MDY0MDQ2WhcNMjYw
OTE2MDY0MDQ2WjAWMRQwEgYDVQQDDAt0aHItdGVzdC1jYTCCASIwDQYJKoZIhvcN
AQEBBQADggEPADCCAQoCggEBAI/BfohgGmCO2JWxIMzCvQ0G/7/ayPfxAJBbpZSW
YmiJpt8NZxTpiMk+FDr10MTG+y4htEJolr/sGoEkOxYMGmrPZkJB6AEPHY6DmfEe
3eOSFcVcoDiSU+ZiGeo8oKuv9C38X8O7lWkSYO4zDYxpBWfCC/5Crf6TF0qRoFmO
Ob/pqyeEFgmtktP/IbWTulKe3/0MgnycrB5vImPFsAtKDXGNDzXkfsqs/kUqKIY7
ZvQY4qlCDmocYFTNXDIFmHknNEdElhzTRX5a60nsGEHyaDv2f5KcWbdaz/CDDzgX
y2jSpgIx1x+8tSweDtcvokha6EDVZMT3yb2V/M5aLchP0n0CAwEAAaNTMFEwHQYD
VR0OBBYEFE6EjQEI/vtnIO9Q7iP7itSNYTtLMB8GA1UdIwQYMBaAFE6EjQEI/vtn
IO9Q7iP7itSNYTtLMA8GA1UdEwEB/wQFMAMBAf8wDQYJKoZIhvcNAQELBQADggEB
AEEmMsjaV51VxXsTRlYYpdA0yK0rn3edvmqsWDVw79ejyMowYukjN1OHK5mRl/+P
KG6jAyZOuejUZ3RDtUTWLSFT8Hy+cf7Ry68LNgnMDLXjMOKi0ioFDlZEhSWoo6OE
bi7VLPoOOuqSPkNHPBHGdKx7Ta3yunpjurD45r0ElUh5TM1AmsiqwdcdlL34CcJz
V/VcQm2gEK+FNtPDEHU5nmKVirXtWwDhrmfSDWTIjDzH7Ut41Kdnukfhp6OUJZSO
PAAZnifcrDG4w8f77G7JIP4sxN+w6sODSmSVwwOVkXUcROtroSTzVfAhGYrP2yY6
HKtblpIAUW3oZvdFx+e/chI=
-----END CERTIFICATE-----
`;

function proxyResponseWithHeaders(headers: IncomingMessage['headers']): IncomingMessage {
  return { headers } as IncomingMessage;
}

describe('Vite dashboard proxy', () => {
  it('keeps legacy self-signed proxy mode when no explicit CA file is configured', () => {
    const tlsOptions = buildDashboardProxyTlsOptions({}, 'http://localhost:8009');

    expect(tlsOptions).toEqual({ secure: false });
  });

  it('validates backend HTTPS through a configured CA file', () => {
    const workdir = tempDir();
    writeFileSync(join(workdir, 'ca.pem'), validCa);

    const tlsOptions = buildDashboardProxyTlsOptions(
      { THR_DASHBOARD_PROXY_CA_FILE: 'ca.pem' },
      'https://localhost:8009',
      workdir,
    );
    if (tlsOptions.agent) agents.push(tlsOptions.agent);

    expect(tlsOptions.secure).toBe(true);
    const configuredCa = tlsOptions.agent?.options.ca?.toString();
    expect(configuredCa).toContain('BEGIN CERTIFICATE');
  });

  it('fails fast when an explicit backend proxy CA targets plain HTTP', () => {
    const workdir = tempDir();
    writeFileSync(join(workdir, 'ca.pem'), validCa);

    expect(() =>
      buildDashboardProxyTlsOptions(
        { THR_DASHBOARD_PROXY_CA_FILE: 'ca.pem' },
        'http://localhost:8009',
        workdir,
      ),
    ).toThrow(/requires an https dashboard proxy target/);
  });

  it('fails fast when an explicit backend proxy CA file is missing', () => {
    const workdir = tempDir();

    expect(() =>
      buildDashboardProxyTlsOptions(
        { THR_DASHBOARD_PROXY_CA_FILE: 'missing.pem' },
        'https://localhost:8009',
        workdir,
      ),
    ).toThrow(/THR_DASHBOARD_PROXY_CA_FILE is not readable/);
  });

  it('fails fast when an explicit backend proxy CA file is invalid', () => {
    const workdir = tempDir();
    writeFileSync(join(workdir, 'invalid.pem'), 'not a certificate');

    expect(() =>
      buildDashboardProxyTlsOptions(
        { THR_DASHBOARD_PROXY_CA_FILE: 'invalid.pem' },
        'https://localhost:8009',
        workdir,
      ),
    ).toThrow(/THR_DASHBOARD_PROXY_CA_FILE is not a valid CA bundle/);
  });

  it('fails fast when an explicit backend proxy CA file is empty', () => {
    const workdir = tempDir();
    writeFileSync(join(workdir, 'empty.pem'), '');

    expect(() =>
      buildDashboardProxyTlsOptions(
        { THR_DASHBOARD_PROXY_CA_FILE: 'empty.pem' },
        'https://localhost:8009',
        workdir,
      ),
    ).toThrow(/THR_DASHBOARD_PROXY_CA_FILE is empty/);
  });
  it('declares proxy routes so backend paths do not fall through to the React app', () => {
    const viteConfigSource = readFileSync(join(process.cwd(), 'vite.config.ts'), 'utf8');

    expect(viteConfigSource).toContain('"/api"');
    expect(viteConfigSource).toContain('"/v1"');
    expect(viteConfigSource).toContain('"/htmx"');
    expect(viteConfigSource).toContain('target: proxyTarget');
  });

  it('strips standard hop-by-hop response headers before HTTPS HTTP/2 forwarding', () => {
    const proxyRes = proxyResponseWithHeaders({
      connection: 'close',
      'keep-alive': 'timeout=5',
      'proxy-connection': 'keep-alive',
      te: 'trailers',
      trailer: 'expires',
      'transfer-encoding': 'chunked',
      upgrade: 'websocket',
      'content-type': 'text/event-stream; charset=utf-8',
      'x-request-id': 'request-123',
      'set-cookie': ['thr_session_id=session-123; Path=/; HttpOnly'],
    });

    stripHopByHopResponseHeaders(proxyRes);

    expect(proxyRes.headers).toEqual({
      'content-type': 'text/event-stream; charset=utf-8',
      'x-request-id': 'request-123',
      'set-cookie': ['thr_session_id=session-123; Path=/; HttpOnly'],
    });
  });

  it('also strips headers named by the Connection header using case-insensitive tokens', () => {
    const proxyRes = proxyResponseWithHeaders({
      connection: ' X-Accel-Buffering , X-Debug-Hop ',
      'X-Accel-Buffering': 'no',
      'x-debug-hop': 'remove-me',
      'x-end-to-end': 'keep-me',
      'cache-control': 'no-cache',
      'set-cookie': ['thr_session_id=session-456; Path=/; HttpOnly'],
    });

    stripHopByHopResponseHeaders(proxyRes);

    expect(proxyRes.headers).toEqual({
      'x-end-to-end': 'keep-me',
      'cache-control': 'no-cache',
      'set-cookie': ['thr_session_id=session-456; Path=/; HttpOnly'],
    });
  });
});
