import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider, useAuth } from '../src/contexts';
import CallDetails from '../src/pages/calls/CallDetails';
import ReportsExport from '../src/pages/reports/ReportsExport';
import type { EstablishmentMembership } from '../src/api/types';

type PendingDownload = {
  id: number;
  path: string;
  resolve: (response: Response) => void;
};

type DownloadSnapshot = {
  clicks: number;
  objectUrls: number;
  revokedUrls: number;
  downloads?: string[];
  pendingDownloads: number;
};

type TestControls = {
  navigate?: (path: string) => void;
  setCurrentEstablishment?: (establishment: EstablishmentMembership) => boolean;
};

declare global {
  interface Window {
    runTenantDownloadRegressionTest?: () => Promise<{
      apiMode: 'fake-controlled-api';
      call: Record<string, DownloadSnapshot>;
      report: Record<string, DownloadSnapshot>;
    }>;
  }
}

const estA: EstablishmentMembership = {
  establishment_id: 'est-a',
  establishment_name: 'Establishment A',
  role: 'admin',
};

const estB: EstablishmentMembership = {
  establishment_id: 'est-b',
  establishment_name: 'Establishment B',
  role: 'admin',
};

const controls: TestControls = {};
const clicks: Array<{ href: string; download: string }> = [];
const objectUrls: string[] = [];
const revokedUrls: string[] = [];
const pendingDownloads: PendingDownload[] = [];

let root: Root | null = null;
let queryClient: QueryClient | null = null;
let nextDownloadId = 0;
let originalCreateObjectURL: typeof URL.createObjectURL | null = null;
let originalRevokeObjectURL: typeof URL.revokeObjectURL | null = null;
let originalAnchorClick: typeof HTMLAnchorElement.prototype.click | null = null;

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

function blobResponse(body: string, contentType: string): Response {
  return new Response(new Blob([body], { type: contentType }), {
    status: 200,
    headers: { 'Content-Type': contentType },
  });
}

function callResponse(callId: string, establishmentId = estA.establishment_id) {
  return {
    call_id: callId,
    provider: 'fake',
    channel: 'browser',
    establishment_id: establishmentId,
    status: 'completed',
    direction: 'inbound',
    from_e164: '+15550000001',
    to_e164: '+15550000002',
    started_at: '2026-09-05T12:00:00.000Z',
    duration_seconds: 30,
    artifacts: {
      transcript: 'available',
      recording: 'available',
      post_call: 'available',
    },
  };
}

function recordingResponse(callId: string) {
  return {
    call_id: callId,
    status: 'available',
    recording_url: `https://recordings.example.test/${callId}.wav`,
    content_type: 'audio/wav',
    duration_seconds: 30,
    file_size_bytes: 128,
  };
}

function authResponse() {
  return jsonResponse({
    user: {
      id: 'user-1',
      email: 'test@example.com',
      is_active: true,
      default_establishment_id: estA.establishment_id,
      created_at: '2026-09-05T00:00:00.000Z',
    },
    memberships: [estA, estB],
  });
}

function resetDownloadInstrumentation() {
  clicks.length = 0;
  objectUrls.length = 0;
  revokedUrls.length = 0;
}

function installDownloadInstrumentation() {
  if (!originalCreateObjectURL) {
    originalCreateObjectURL = URL.createObjectURL;
    originalRevokeObjectURL = URL.revokeObjectURL;
    originalAnchorClick = HTMLAnchorElement.prototype.click;
  }
  URL.createObjectURL = (blob: Blob | MediaSource) => {
    const url = `blob:tenant-download-${objectUrls.length + 1}`;
    objectUrls.push(url);
    void blob;
    return url;
  };
  URL.revokeObjectURL = (url: string) => {
    revokedUrls.push(url);
  };
  HTMLAnchorElement.prototype.click = function click() {
    clicks.push({
      href: this.href,
      download: this.download,
    });
  };
}

function restoreDownloadInstrumentation() {
  if (originalCreateObjectURL) URL.createObjectURL = originalCreateObjectURL;
  if (originalRevokeObjectURL) URL.revokeObjectURL = originalRevokeObjectURL;
  if (originalAnchorClick) HTMLAnchorElement.prototype.click = originalAnchorClick;
}

function installFetchMock() {
  window.localStorage.clear();
  window.localStorage.setItem('access_token', 'tenant-download-test-token');
  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input));

    if (url.pathname === '/api/v1/auth/me') {
      return authResponse();
    }

    const callMatch = url.pathname.match(/^\/api\/v1\/calls\/([^/]+)$/);
    if (callMatch) {
      return jsonResponse(callResponse(callMatch[1]));
    }

    const transcriptMatch = url.pathname.match(/^\/api\/v1\/calls\/([^/]+)\/transcript$/);
    if (transcriptMatch) {
      return jsonResponse({
        call_id: transcriptMatch[1],
        items: [],
        cursor: null,
        is_complete: true,
      });
    }

    const recordingMatch = url.pathname.match(/^\/api\/v1\/calls\/([^/]+)\/recording$/);
    if (recordingMatch) {
      return jsonResponse(recordingResponse(recordingMatch[1]));
    }

    const contentMatch = url.pathname.match(/^\/api\/v1\/calls\/([^/]+)\/recording\/content$/);
    if (contentMatch) {
      return deferDownload(url.pathname, () =>
        blobResponse(`audio:${contentMatch[1]}`, 'audio/wav')
      );
    }

    if (url.pathname === '/api/v1/reports/calls.csv') {
      const establishmentId = url.searchParams.get('establishment_id') ?? 'none';
      const days = url.searchParams.get('days') ?? 'unknown';
      const limit = url.searchParams.get('limit') ?? 'unknown';
      void init;
      return deferDownload(url.pathname, () =>
        blobResponse(`establishment_id,days,limit\n${establishmentId},${days},${limit}\n`, 'text/csv')
      );
    }

    return new Response(`Unexpected request: ${url.toString()}`, { status: 500 });
  };
}

function deferDownload(path: string, makeResponse: () => Response): Promise<Response> {
  return new Promise<Response>((resolve) => {
    pendingDownloads.push({
      id: ++nextDownloadId,
      path,
      resolve: () => resolve(makeResponse()),
    });
  });
}

function resetHarnessState() {
  unmount();
  queryClient = null;
  controls.navigate = undefined;
  controls.setCurrentEstablishment = undefined;
  nextDownloadId = 0;
  pendingDownloads.length = 0;
  resetDownloadInstrumentation();
  installFetchMock();
}

function HarnessControls() {
  const navigate = useNavigate();
  const { setCurrentEstablishment } = useAuth();

  useEffect(() => {
    controls.navigate = navigate;
    controls.setCurrentEstablishment = setCurrentEstablishment;
  }, [navigate, setCurrentEstablishment]);

  return null;
}

function render(initialPath: string) {
  if (!queryClient) {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
  }
  if (!root) {
    root = createRoot(document.getElementById('root') as HTMLElement);
  }
  root.render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[initialPath]}>
        <AuthProvider>
          <HarnessControls />
          <Routes>
            <Route path="/calls/:id" element={<CallDetails />} />
            <Route path="/reports/export" element={<ReportsExport />} />
            <Route path="/dashboard" element={<div data-testid="dashboard">Dashboard</div>} />
            <Route path="/other" element={<div data-testid="other">Other route</div>} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

function unmount() {
  root?.unmount();
  root = null;
}

function waitFor(assertion: () => void, timeoutMs = 5000): Promise<void> {
  const startedAt = performance.now();
  return new Promise((resolve, reject) => {
    const check = () => {
      try {
        assertion();
        resolve();
      } catch (error) {
        if (performance.now() - startedAt >= timeoutMs) {
          reject(error);
          return;
        }
        setTimeout(check, 20);
      }
    };
    check();
  });
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

async function nextTick() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

async function clickButtonByText(text: string) {
  await waitFor(() => {
    const button = [...document.querySelectorAll('button')]
      .find((candidate) => candidate.textContent?.includes(text));
    assert(button, `Button not found: ${text}`);
    assert(!(button as HTMLButtonElement).disabled, `Button disabled: ${text}`);
  });
  const button = [...document.querySelectorAll('button')]
    .find((candidate) => candidate.textContent?.includes(text)) as HTMLButtonElement;
  button.click();
}

function resolveOldestDownload() {
  const pending = pendingDownloads.shift();
  assert(pending, 'No pending download to resolve');
  pending.resolve(blobResponse(`resolved:${pending.path}`, 'application/octet-stream'));
}

async function flushAfterResolve() {
  await nextTick();
  await nextTick();
}

function snapshot(includeDownloads = false): DownloadSnapshot {
  return {
    clicks: clicks.length,
    objectUrls: objectUrls.length,
    revokedUrls: revokedUrls.length,
    ...(includeDownloads ? { downloads: clicks.map((entry) => entry.download) } : {}),
    pendingDownloads: pendingDownloads.length,
  };
}

async function runCallDownloadScenario(
  invalidate: 'unmount' | 'routeResourceChange' | 'tenantChange' | 'none'
): Promise<DownloadSnapshot> {
  resetHarnessState();
  render('/calls/call-a');
  await clickButtonByText('Download audio');
  await waitFor(() => assert(pendingDownloads.length === 1, 'Recording content request not pending'));

  if (invalidate === 'unmount') {
    unmount();
  } else if (invalidate === 'routeResourceChange') {
    controls.navigate?.('/calls/call-b');
  } else if (invalidate === 'tenantChange') {
    controls.setCurrentEstablishment?.(estB);
  }

  resolveOldestDownload();
  await flushAfterResolve();
  const result = snapshot(invalidate === 'none');
  unmount();
  return result;
}

async function runReportDownloadScenario(
  invalidate: 'unmount' | 'tenantChange' | 'none'
): Promise<DownloadSnapshot> {
  resetHarnessState();
  render('/reports/export');
  await clickButtonByText('Download calls CSV');
  await waitFor(() => assert(pendingDownloads.length === 1, 'CSV export request not pending'));

  if (invalidate === 'unmount') {
    unmount();
  } else if (invalidate === 'tenantChange') {
    controls.setCurrentEstablishment?.(estB);
  }

  resolveOldestDownload();
  await flushAfterResolve();
  const result = snapshot(invalidate === 'none');
  unmount();
  return result;
}

window.runTenantDownloadRegressionTest = async () => {
  installDownloadInstrumentation();
  try {
    return {
      apiMode: 'fake-controlled-api',
      call: {
        unmount: await runCallDownloadScenario('unmount'),
        routeResourceChange: await runCallDownloadScenario('routeResourceChange'),
        tenantChange: await runCallDownloadScenario('tenantChange'),
        liveSamePage: await runCallDownloadScenario('none'),
      },
      report: {
        unmount: await runReportDownloadScenario('unmount'),
        tenantChange: await runReportDownloadScenario('tenantChange'),
        liveSamePage: await runReportDownloadScenario('none'),
      },
    };
  } finally {
    unmount();
    restoreDownloadInstrumentation();
    window.localStorage.clear();
    pendingDownloads.length = 0;
  }
};
