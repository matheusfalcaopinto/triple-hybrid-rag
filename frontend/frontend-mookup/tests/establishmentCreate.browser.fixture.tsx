import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter, Route, Routes, useLocation, useNavigate, useParams } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider, useAuth } from '../src/contexts';
import EstablishmentNew from '../src/pages/establishments/EstablishmentNew';
import type { EstablishmentMembership } from '../src/api/types';

type Mode =
  | 'success'
  | 'post-failure'
  | 'refresh-failure'
  | 'defer-post'
  | 'defer-refresh';

type PendingResponse = {
  resolve: (response: Response) => void;
};

type Snapshot = {
  posts: number;
  meRequests: number;
  path: string;
  currentTenant?: string | null;
  memberships?: string[];
  nameValue?: string;
  slugValue?: string;
  hasFailureMessage?: boolean;
  hasCreatedButRefreshFailedMessage?: boolean;
  refreshButtonRetriesOnlyGet?: boolean;
  pendingPosts?: number;
  unhandledRejections: number;
};

declare global {
  interface Window {
    runEstablishmentCreateRegressionTest?: () => Promise<{
      apiMode: 'fake-controlled-api';
      success: Snapshot;
      postFailure: Snapshot;
      refreshFailure: Snapshot;
      unmountDuringCreate: Snapshot;
      unmountDuringRefresh: Snapshot;
      duplicatePendingSubmit: Snapshot;
    }>;
  }
}

const existingMembership: EstablishmentMembership = {
  establishment_id: 'est-existing',
  establishment_name: 'Existing Tenant',
  role: 'admin',
};

const createdMembership: EstablishmentMembership = {
  establishment_id: 'est-created',
  establishment_name: 'Created Tenant',
  role: 'admin',
};

const controls: {
  auth?: ReturnType<typeof useAuth>;
  navigate?: (path: string) => void;
  path: string;
} = { path: '/establishments/new' };

let root: Root | null = null;
let queryClient: QueryClient | null = null;
let mode: Mode = 'success';
let postRequests = 0;
let meRequests = 0;
let refreshFailuresRemaining = 0;
let pendingPost: PendingResponse | null = null;
let pendingRefresh: PendingResponse | null = null;
let created = false;
let unhandledRejections: unknown[] = [];

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    statusText: status >= 200 && status < 300 ? 'OK' : 'Error',
    headers: { 'Content-Type': 'application/json' },
  });
}

function userResponse(includeCreated: boolean): Response {
  return jsonResponse({
    user: {
      id: 'user-1',
      email: 'test@example.com',
      is_active: true,
      default_establishment_id: existingMembership.establishment_id,
      created_at: '2026-09-05T00:00:00.000Z',
    },
    memberships: includeCreated
      ? [existingMembership, createdMembership]
      : [existingMembership],
  });
}

function createResponse(): Response {
  return jsonResponse({
    id: createdMembership.establishment_id,
    name: createdMembership.establishment_name,
    slug: 'created-tenant',
    timezone: 'America/Sao_Paulo',
    is_active: true,
    created_at: '2026-09-05T00:00:00.000Z',
  });
}

function installFetchMock() {
  window.localStorage.clear();
  window.localStorage.setItem('access_token', 'establishment-create-token');
  window.addEventListener('unhandledrejection', captureUnhandledRejection);
  window.fetch = async (input) => {
    const url = new URL(input instanceof Request ? input.url : String(input));

    if (url.pathname === '/api/v1/auth/me') {
      meRequests += 1;
      if (mode === 'defer-refresh' && created && !pendingRefresh) {
        return new Promise<Response>((resolve) => {
          pendingRefresh = { resolve };
        });
      }
      if (refreshFailuresRemaining > 0 && created) {
        refreshFailuresRemaining -= 1;
        return jsonResponse({ detail: 'refresh failed' }, 500);
      }
      return userResponse(created);
    }

    if (url.pathname === '/api/v1/establishments') {
      postRequests += 1;
      if (mode === 'post-failure') {
        return jsonResponse({ detail: 'create failed' }, 500);
      }
      if (mode === 'defer-post' && !pendingPost) {
        return new Promise<Response>((resolve) => {
          pendingPost = { resolve };
        });
      }
      created = true;
      return createResponse();
    }

    return new Response(`Unexpected request: ${url.toString()}`, { status: 500 });
  };
}

function captureUnhandledRejection(event: PromiseRejectionEvent) {
  unhandledRejections.push(event.reason);
  event.preventDefault();
}

function resetHarnessState(nextMode: Mode) {
  unmount();
  queryClient = null;
  mode = nextMode;
  postRequests = 0;
  meRequests = 0;
  refreshFailuresRemaining = nextMode === 'refresh-failure' ? 1 : 0;
  pendingPost = null;
  pendingRefresh = null;
  created = false;
  unhandledRejections = [];
  controls.auth = undefined;
  controls.navigate = undefined;
  controls.path = '/establishments/new';
  window.removeEventListener('unhandledrejection', captureUnhandledRejection);
  installFetchMock();
}

function HarnessControls() {
  const auth = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    controls.auth = auth;
    controls.navigate = navigate;
    controls.path = location.pathname;
  }, [auth, navigate, location.pathname]);

  return null;
}

function DetailsRoute() {
  const { id = '' } = useParams();
  return <div data-testid="details">Establishment details {id}</div>;
}

function render() {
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
      <MemoryRouter initialEntries={['/establishments/new']}>
        <AuthProvider>
          <HarnessControls />
          <Routes>
            <Route path="/establishments/new" element={<EstablishmentNew />} />
            <Route path="/establishments/:id" element={<DetailsRoute />} />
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

async function waitForReadyForm() {
  await waitFor(() => {
    assert(document.querySelector<HTMLInputElement>('#establishment-name'), 'Name input missing');
    assert(controls.auth?.currentEstablishment?.establishment_id, 'Auth not loaded');
  });
}

function fillForm(name: string, slug = '') {
  const nameInput = document.querySelector<HTMLInputElement>('#establishment-name');
  const slugInput = document.querySelector<HTMLInputElement>('#establishment-slug');
  assert(nameInput, 'Name input missing');
  assert(slugInput, 'Slug input missing');
  const valueSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  assert(valueSetter, 'Input value setter missing');
  valueSetter.call(nameInput, name);
  nameInput.dispatchEvent(new Event('input', { bubbles: true }));
  valueSetter.call(slugInput, slug);
  slugInput.dispatchEvent(new Event('input', { bubbles: true }));
}

function submitForm() {
  const form = document.querySelector<HTMLFormElement>('form');
  assert(form, 'Create form missing');
  form.requestSubmit();
}

function fieldValue(selector: string): string {
  const input = document.querySelector<HTMLInputElement>(selector);
  assert(input, `Input missing: ${selector}`);
  return input.value;
}

function bodyHas(...words: string[]) {
  const text = document.body.textContent?.toLowerCase() ?? '';
  return words.every((word) => text.includes(word.toLowerCase()));
}

function hasAlert() {
  return Boolean(document.querySelector('[role="alert"]'));
}

function baseSnapshot(extra: Partial<Snapshot> = {}): Snapshot {
  return {
    posts: postRequests,
    meRequests,
    path: controls.path,
    unhandledRejections: unhandledRejections.length,
    ...extra,
  };
}

async function runSuccessScenario(): Promise<Snapshot> {
  resetHarnessState('success');
  render();
  await waitForReadyForm();
  fillForm('Created Tenant', 'created-tenant');
  submitForm();
  await waitFor(() => assert(controls.path === '/establishments/est-created', 'Not on details route'));
  const auth = controls.auth;
  assert(auth, 'Auth missing after create');
  const memberships = auth.user?.establishments.map((entry) => entry.establishment_id) ?? [];
  unmount();
  return baseSnapshot({
    currentTenant: auth.currentEstablishment?.establishment_id ?? null,
    memberships,
  });
}

async function runPostFailureScenario(): Promise<Snapshot> {
  resetHarnessState('post-failure');
  render();
  await waitForReadyForm();
  fillForm('Failure Tenant', 'failure-tenant');
  submitForm();
  await waitFor(() => assert(postRequests === 1, 'POST not attempted'));
  await waitFor(() => assert(hasAlert(), 'Create failure message not visible'));
  await nextTick();
  const result = baseSnapshot({
    nameValue: fieldValue('#establishment-name'),
    slugValue: fieldValue('#establishment-slug'),
    hasFailureMessage: hasAlert(),
  });
  unmount();
  return result;
}

async function runRefreshFailureScenario(): Promise<Snapshot> {
  resetHarnessState('refresh-failure');
  render();
  await waitForReadyForm();
  fillForm('Created Tenant', 'created-tenant');
  submitForm();
  await waitFor(() => assert(postRequests === 1, 'POST not attempted'));
  await waitFor(() =>
    assert(bodyHas('created') && bodyHas('refresh') && bodyHas('failed'), 'Refresh failure state missing')
  );
  const postsAfterFailure = postRequests;
  const refreshButton = [...document.querySelectorAll('button')]
    .find((button) => button.textContent?.toLowerCase().includes('refresh'));
  assert(refreshButton, 'Refresh access button missing');
  refreshButton.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  await waitFor(() => assert(controls.path === '/establishments/est-created', 'Retry did not navigate'));
  const memberships = controls.auth?.user?.establishments.map((entry) => entry.establishment_id) ?? [];
  const result = baseSnapshot({
    memberships,
    hasCreatedButRefreshFailedMessage: true,
    refreshButtonRetriesOnlyGet: postRequests === postsAfterFailure,
  });
  unmount();
  return result;
}

async function runUnmountDuringCreateScenario(): Promise<Snapshot> {
  resetHarnessState('defer-post');
  render();
  await waitForReadyForm();
  fillForm('Created Tenant', 'created-tenant');
  submitForm();
  await waitFor(() => assert(pendingPost, 'Deferred POST not pending'));
  controls.navigate?.('/other');
  created = true;
  pendingPost?.resolve(createResponse());
  pendingPost = null;
  await nextTick();
  await nextTick();
  const result = baseSnapshot();
  unmount();
  return result;
}

async function runUnmountDuringRefreshScenario(): Promise<Snapshot> {
  resetHarnessState('defer-refresh');
  render();
  await waitForReadyForm();
  fillForm('Created Tenant', 'created-tenant');
  submitForm();
  await waitFor(() => assert(pendingRefresh, 'Deferred refresh not pending'));
  controls.navigate?.('/other');
  pendingRefresh?.resolve(userResponse(true));
  pendingRefresh = null;
  await nextTick();
  await nextTick();
  const result = baseSnapshot();
  unmount();
  return result;
}

async function runDuplicatePendingSubmitScenario(): Promise<Snapshot> {
  resetHarnessState('defer-post');
  render();
  await waitForReadyForm();
  fillForm('Created Tenant', 'created-tenant');
  submitForm();
  submitForm();
  await waitFor(() => assert(pendingPost, 'Deferred POST not pending'));
  await nextTick();
  const result = baseSnapshot({ pendingPosts: pendingPost ? 1 : 0 });
  unmount();
  return result;
}

window.runEstablishmentCreateRegressionTest = async () => {
  try {
    return {
      apiMode: 'fake-controlled-api',
      success: await runSuccessScenario(),
      postFailure: await runPostFailureScenario(),
      refreshFailure: await runRefreshFailureScenario(),
      unmountDuringCreate: await runUnmountDuringCreateScenario(),
      unmountDuringRefresh: await runUnmountDuringRefreshScenario(),
      duplicatePendingSubmit: await runDuplicatePendingSubmitScenario(),
    };
  } finally {
    unmount();
    window.removeEventListener('unhandledrejection', captureUnhandledRejection);
    window.localStorage.clear();
    pendingPost = null;
    pendingRefresh = null;
  }
};
