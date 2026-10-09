import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider, useAuth } from '../src/contexts';
import SettingsApiKeys from '../src/pages/settings/SettingsApiKeys';
import type { EstablishmentMembership } from '../src/api/types';

type ScenarioSnapshot = Record<string, unknown> & {
  unhandledRejections: number;
  windowErrors: number;
};

type ClipboardMode = 'resolve' | 'reject' | 'defer' | 'unavailable';

type Deferred = {
  promise: Promise<void>;
  resolve: () => void;
  reject: (error: Error) => void;
};

declare global {
  interface Window {
    runApiKeyClipboardRegressionTest?: () => Promise<{
      apiMode: 'fake-api-key-clipboard-api';
      pendingNoCopied: ScenarioSnapshot;
      resolveSuccess: ScenarioSnapshot;
      rejectedCopy: ScenarioSnapshot;
      unavailableClipboard: ScenarioSnapshot;
      retryAfterFailure: ScenarioSnapshot;
      staleAfterClose: ScenarioSnapshot;
      staleAfterReplacement: ScenarioSnapshot;
      staleAfterTenantSwitch: ScenarioSnapshot;
      staleAfterUnmount: ScenarioSnapshot;
      timerOwnership: ScenarioSnapshot;
      unexpectedRequests: string[];
    }>;
  }
}

const tenantA: EstablishmentMembership = {
  establishment_id: 'est-a',
  establishment_name: 'Establishment A',
  role: 'admin',
};

const tenantB: EstablishmentMembership = {
  establishment_id: 'est-b',
  establishment_name: 'Establishment B',
  role: 'admin',
};

const controls: {
  auth?: ReturnType<typeof useAuth>;
  path: string;
} = { path: '/settings/api-keys' };

let root: Root | null = null;
let queryClient: QueryClient | null = null;
let activeTenant = tenantA;
let keyList = [listKey('key-existing', 'Existing key', tenantA.establishment_id)];
let generatedIndex = 0;
let rotateIndex = 0;
let apiKeyPosts = 0;
let unexpectedRequests: string[] = [];
let allUnexpectedRequests: string[] = [];
let unhandledRejections: unknown[] = [];
let windowErrors: unknown[] = [];
let copyCalls = 0;
let copiedTexts: string[] = [];
let clipboardMode: ClipboardMode = 'resolve';
let activeCopy: Deferred | null = null;
let originalClipboardDescriptor: PropertyDescriptor | undefined;
let timerSpyInstalled = false;
let originalSetTimeout: typeof window.setTimeout | null = null;
let originalClearTimeout: typeof window.clearTimeout | null = null;
let nextCopyTimerId = 100_000;
let copyResetTimers: {
  id: number;
  handler: TimerHandler;
  args: any[];
  cleared: boolean;
  ran: boolean;
}[] = [];

function listKey(id: string, name: string, tenantId: string) {
  return {
    id,
    establishment_id: tenantId,
    name,
    prefix: `op_${id.slice(-4)}`,
    status: 'active',
    is_active: true,
    scopes: ['calls'],
    rate_limit: 120,
    last_used_at: undefined,
    created_at: '2026-09-11T00:00:00.000Z',
  };
}

function createdKey(secret: string, id: string, tenantId = activeTenant.establishment_id) {
  return {
    ...listKey(id, `Created ${id}`, tenantId),
    prefix: secret.slice(0, 8),
    key: secret,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    statusText: status >= 200 && status < 300 ? 'OK' : 'Error',
    headers: { 'Content-Type': 'application/json' },
  });
}

function authResponse(): Response {
  return jsonResponse({
    user: {
      id: 'clipboard-user',
      email: 'clipboard@example.com',
      display_name: 'Clipboard Tester',
      is_active: true,
      is_superuser: false,
      default_establishment_id: tenantA.establishment_id,
      created_at: '2026-09-11T00:00:00.000Z',
    },
    memberships: [tenantA, tenantB],
  });
}

function installFetchMock() {
  window.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (url.pathname === '/api/v1/auth/me') {
      return authResponse();
    }

    if (url.pathname === '/api/v1/api-keys' && request.method === 'GET') {
      const tenantId = url.searchParams.get('establishment_id');
      return jsonResponse(keyList.filter((key) => key.establishment_id === tenantId));
    }

    if (url.pathname === '/api/v1/api-keys' && request.method === 'POST') {
      apiKeyPosts += 1;
      const body = await requestBody(request);
      const tenantId = url.searchParams.get('establishment_id') ?? activeTenant.establishment_id;
      const secret = String((body as { name?: string } | null)?.name ?? '').includes('Pending')
        ? 'op_live_pending_secret'
        : `op_live_generated_secret_${generatedIndex += 1}`;
      const created = createdKey(secret, `key-created-${generatedIndex}`, tenantId);
      const { key: _secret, ...listedKey } = created;
      keyList = [...keyList, listedKey];
      return jsonResponse(created, 201);
    }

    const rotateMatch = url.pathname.match(/^\/api\/v1\/api-keys\/([^/]+)\/rotate$/);
    if (rotateMatch && request.method === 'POST') {
      rotateIndex += 1;
      return jsonResponse(createdKey(
        `op_live_rotated_secret_${rotateIndex}`,
        `key-rotated-${rotateIndex}`,
        url.searchParams.get('establishment_id') ?? activeTenant.establishment_id
      ));
    }

    const apiKeyMatch = url.pathname.match(/^\/api\/v1\/api-keys\/([^/]+)$/);
    if (apiKeyMatch && (request.method === 'PATCH' || request.method === 'DELETE')) {
      return jsonResponse(request.method === 'DELETE' ? { message: 'revoked' } : listKey(apiKeyMatch[1], 'Updated', activeTenant.establishment_id));
    }

    const message = `Unexpected request: ${request.method} ${url.pathname}`;
    unexpectedRequests.push(message);
    allUnexpectedRequests.push(message);
    console.error(message);
    return new Response(message, { status: 500 });
  };
}

async function requestBody(request: Request): Promise<unknown> {
  try {
    return await request.clone().json();
  } catch {
    return null;
  }
}

function installClipboardMock(mode: ClipboardMode) {
  clipboardMode = mode;
  activeCopy = null;
  if (!originalClipboardDescriptor) {
    originalClipboardDescriptor = Object.getOwnPropertyDescriptor(Navigator.prototype, 'clipboard')
      ?? Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  }
  if (mode === 'unavailable') {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: undefined,
    });
    return;
  }
  Object.defineProperty(navigator, 'clipboard', {
    configurable: true,
    value: {
      writeText: (value: string) => {
        copyCalls += 1;
        copiedTexts.push(value);
        if (clipboardMode === 'reject') {
          return Promise.reject(new Error(`Clipboard denied for ${value}`));
        }
        if (clipboardMode === 'defer') {
          activeCopy = deferred();
          return activeCopy.promise;
        }
        return Promise.resolve();
      },
    },
  });
}

function restoreClipboardMock() {
  if (originalClipboardDescriptor) {
    Object.defineProperty(navigator, 'clipboard', originalClipboardDescriptor);
  } else {
    Reflect.deleteProperty(navigator, 'clipboard');
  }
}

function installCopyResetTimerSpy() {
  if (timerSpyInstalled) return;
  originalSetTimeout = window.setTimeout.bind(window) as typeof window.setTimeout;
  originalClearTimeout = window.clearTimeout.bind(window) as typeof window.clearTimeout;
  window.setTimeout = ((handler: TimerHandler, timeout?: number, ...args: any[]) => {
    if (timeout === 2000) {
      const id = nextCopyTimerId;
      nextCopyTimerId += 1;
      copyResetTimers.push({ id, handler, args, cleared: false, ran: false });
      return id;
    }
    return originalSetTimeout ? originalSetTimeout(handler, timeout, ...args) : 0;
  }) as typeof window.setTimeout;
  window.clearTimeout = ((handle?: number) => {
    const timer = copyResetTimers.find((candidate) => candidate.id === handle);
    if (timer) {
      timer.cleared = true;
      return;
    }
    originalClearTimeout?.(handle);
  }) as typeof window.clearTimeout;
  timerSpyInstalled = true;
}

function resetCopyTimerEvidence() {
  copyResetTimers = [];
  nextCopyTimerId = 100_000;
}

function activeCopyResetTimerCount() {
  return copyResetTimers.filter((timer) => !timer.cleared && !timer.ran).length;
}

function latestCopyResetTimerId() {
  return copyResetTimers.length > 0 ? copyResetTimers[copyResetTimers.length - 1].id : null;
}

function copyResetTimerActive(id: number | null) {
  return copyResetTimers.some((timer) => timer.id === id && !timer.cleared && !timer.ran);
}

function runCopyResetTimer(id: number | null) {
  const timer = copyResetTimers.find((candidate) => candidate.id === id);
  if (!timer || timer.cleared || timer.ran) return;
  timer.ran = true;
  if (typeof timer.handler === 'function') {
    timer.handler(...timer.args);
  }
}

function deferred(): Deferred {
  let resolve!: () => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<void>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

function HarnessControls() {
  const auth = useAuth();
  const location = useLocation();

  useEffect(() => {
    controls.auth = auth;
    controls.path = location.pathname;
  }, [auth, location.pathname]);

  return null;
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
      <MemoryRouter initialEntries={['/settings/api-keys']}>
        <AuthProvider>
          <HarnessControls />
          <SettingsApiKeys />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

function unmount() {
  root?.unmount();
  root = null;
}

function resetScenario(options: { tenant?: EstablishmentMembership } = {}) {
  unmount();
  queryClient = null;
  activeTenant = options.tenant ?? tenantA;
  keyList = [listKey('key-existing', 'Existing key', activeTenant.establishment_id)];
  generatedIndex = 0;
  rotateIndex = 0;
  apiKeyPosts = 0;
  unexpectedRequests = [];
  unhandledRejections = [];
  windowErrors = [];
  copyCalls = 0;
  copiedTexts = [];
  activeCopy = null;
  installCopyResetTimerSpy();
  resetCopyTimerEvidence();
  controls.auth = undefined;
  controls.path = '/settings/api-keys';
  window.removeEventListener('unhandledrejection', captureUnhandledRejection);
  window.removeEventListener('error', captureWindowError);
  window.addEventListener('unhandledrejection', captureUnhandledRejection);
  window.addEventListener('error', captureWindowError);
  window.localStorage.clear();
  window.localStorage.setItem('access_token', 'clipboard-regression-token');
  window.localStorage.setItem('current_establishment_id', activeTenant.establishment_id);
  installFetchMock();
  installClipboardMock('resolve');
}

function captureUnhandledRejection(event: PromiseRejectionEvent) {
  unhandledRejections.push(event.reason);
  event.preventDefault();
}

function captureWindowError(event: ErrorEvent) {
  windowErrors.push(event.error ?? event.message);
  event.preventDefault();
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

async function nextTick() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

function text() {
  return document.body.textContent ?? '';
}

function bodyIncludes(value: string) {
  return text().toLowerCase().includes(value.toLowerCase());
}

function buttonsByText(name: string): HTMLButtonElement[] {
  return [...document.querySelectorAll<HTMLButtonElement>('button')]
    .filter((candidate) => candidate.textContent?.trim().toLowerCase() === name.toLowerCase());
}

function buttonByText(name: string, position: 'first' | 'last' = 'first'): HTMLButtonElement {
  const buttons = buttonsByText(name);
  const button = position === 'last' ? buttons[buttons.length - 1] : buttons[0];
  assert(button, `Button missing: ${name}`);
  return button;
}

function fieldByLabel<T extends HTMLInputElement>(labelText: string): T {
  const labels = [...document.querySelectorAll<HTMLLabelElement>('label')];
  const label = labels.find((candidate) => candidate.textContent?.trim().toLowerCase() === labelText.toLowerCase());
  assert(label, `Label missing: ${labelText}`);
  const control = label.htmlFor
    ? document.getElementById(label.htmlFor)
    : label.querySelector('input');
  assert(control, `Control missing for label: ${labelText}`);
  return control as T;
}

function setInputValue(input: HTMLInputElement, value: string) {
  const valueSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  assert(valueSetter, 'Input value setter missing');
  valueSetter.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

function click(element: HTMLElement) {
  element.click();
}

function createdKeyModal(): HTMLElement | null {
  const heading = [...document.querySelectorAll<HTMLHeadingElement>('h3')]
    .find((candidate) => candidate.textContent?.trim() === 'API Key Created');
  return heading?.closest<HTMLElement>('.card') ?? null;
}

function requireCreatedKeyModal(): HTMLElement {
  const modal = createdKeyModal();
  assert(modal, 'API Key Created modal missing');
  return modal;
}

function modalSecretText() {
  return requireCreatedKeyModal().querySelector('code')?.textContent ?? '';
}

function modalIncludes(value: string) {
  return Boolean(value) && (createdKeyModal()?.textContent ?? '').includes(value);
}

function copiedIconVisible() {
  return Boolean(createdKeyModal()?.querySelector('.lucide-check'));
}

function copyIconVisible() {
  return Boolean(createdKeyModal()?.querySelector('.lucide-copy'));
}

function modalCopyButton(): HTMLButtonElement {
  const secret = requireCreatedKeyModal().querySelector('code');
  assert(secret, 'Created key secret missing');
  const row = secret.parentElement;
  const button = row?.querySelector<HTMLButtonElement>('button');
  assert(button, 'Copy button missing');
  return button;
}

async function waitForReady() {
  await waitFor(() => {
    assert(controls.auth?.currentEstablishment?.establishment_id, 'Auth not loaded');
    assert(bodyIncludes('API Keys'), 'API keys page heading missing');
  });
}

async function createKey(name = 'Generated Key') {
  click(buttonByText('Generate Key', 'first'));
  await waitFor(() => assert(Boolean(document.getElementById('keyName')), 'Create form missing'));
  const nameInput = fieldByLabel<HTMLInputElement>('Key Name');
  setInputValue(nameInput, name);
  await waitFor(() => assert(nameInput.value === name, 'Key name input did not update'));
  await nextTick();
  const calls = [...document.querySelectorAll<HTMLElement>('.ui-badge')]
    .find((candidate) => candidate.textContent?.trim() === 'Calls');
  assert(calls, 'Calls permission missing');
  click(calls);
  await nextTick();
  const submit = buttonByText('Generate Key', 'last');
  await waitFor(() => {
    assert(!submit.disabled, createKeyDiagnostics('Create submit never became enabled'));
  });
  click(submit);
  await waitFor(() => assert(apiKeyPosts > 0, createKeyDiagnostics('Create API key POST missing')));
  await waitFor(() => assert(Boolean(createdKeyModal()), createKeyDiagnostics('Created key modal missing')));
}

function createKeyDiagnostics(reason: string) {
  const keyName = document.getElementById('keyName');
  return JSON.stringify({
    reason,
    apiKeyPosts,
    bodyText: text().slice(0, 1000),
    buttons: buttonsByText('Generate Key').map((button, index) => ({
      index,
      disabled: button.disabled,
      text: button.textContent?.trim() ?? '',
    })),
    keyNameValue: keyName instanceof HTMLInputElement ? keyName.value : null,
    selectedBadges: [...document.querySelectorAll<HTMLElement>('.ui-badge--default')]
      .map((badge) => badge.textContent?.trim() ?? ''),
    unexpectedRequests,
  });
}

async function rotateExistingKey() {
  const rotateButton = [...document.querySelectorAll<HTMLButtonElement>('button')]
    .find((candidate) => candidate.querySelector('.lucide-rotate-cw'));
  assert(rotateButton, 'Rotate button missing');
  click(rotateButton);
  await waitFor(() => assert(Boolean(createdKeyModal()), 'Rotated key modal missing'));
}

function closeModal() {
  click(buttonByText('Done'));
}

function alertText() {
  return document.querySelector('[role="alert"]')?.textContent ?? '';
}

function hasSafeActionableClipboardError(secret: string) {
  const message = alertText();
  const lower = message.toLowerCase();
  return Boolean(message)
    && !message.includes(secret)
    && !lower.includes('op_live')
    && (lower.includes('clipboard') || lower.includes('copy'))
    && (lower.includes('manual') || lower.includes('select') || lower.includes('retry'));
}

function baseSnapshot(extra: Record<string, unknown> = {}): ScenarioSnapshot {
  return {
    unhandledRejections: unhandledRejections.length,
    windowErrors: windowErrors.length,
    ...extra,
  };
}

async function runPendingAndResolveScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Pending Key');
  installClipboardMock('defer');
  click(modalCopyButton());
  await nextTick();
  const pendingNoCopied = baseSnapshot({
    copiedBeforeResolve: copiedIconVisible(),
    resetTimersBeforeResolve: activeCopyResetTimerCount(),
    copyCalls,
    copiedText: copiedTexts[0],
  });
  activeCopy?.resolve();
  await waitFor(() => assert(copiedIconVisible(), 'Copied success state missing'));
  const resolveSuccess = baseSnapshot({
    copiedAfterResolve: copiedIconVisible(),
    resetTimersAfterResolve: activeCopyResetTimerCount(),
    alertVisible: Boolean(alertText()),
    secretStillVisible: modalIncludes('op_live_pending_secret'),
  });
  unmount();
  return { pendingNoCopied, resolveSuccess };
}

async function runRejectedScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Rejected Key');
  const secret = modalSecretText();
  installClipboardMock('reject');
  click(modalCopyButton());
  await waitFor(() => assert(Boolean(alertText()) || unhandledRejections.length > 0, 'Copy rejection did not settle'));
  const snapshot = baseSnapshot({
    copiedAfterReject: copiedIconVisible(),
    safeActionableError: hasSafeActionableClipboardError(secret),
    secretStillVisible: modalIncludes(secret),
    leakedSecretInUi: alertText().includes(secret) || alertText().includes('op_live'),
  });
  unmount();
  return snapshot;
}

async function runUnavailableScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Unavailable Key');
  const secret = modalSecretText();
  installClipboardMock('unavailable');
  click(modalCopyButton());
  await waitFor(() => assert(Boolean(alertText()) || windowErrors.length > 0, 'Unavailable clipboard did not settle'));
  const snapshot = baseSnapshot({
    copiedWithoutClipboard: copiedIconVisible(),
    safeActionableError: hasSafeActionableClipboardError(secret),
    secretStillVisible: modalIncludes(secret),
    leakedSecretInUi: alertText().includes(secret) || alertText().includes('op_live'),
  });
  unmount();
  return snapshot;
}

async function runRetryScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Retry Key');
  installClipboardMock('reject');
  click(modalCopyButton());
  await waitFor(() => assert(Boolean(alertText()) || unhandledRejections.length > 0, 'Initial copy failure missing'));
  const firstFailureVisible = Boolean(alertText());
  installClipboardMock('resolve');
  click(modalCopyButton());
  await waitFor(() => assert(copiedIconVisible(), 'Retry success missing'));
  const snapshot = baseSnapshot({
    firstFailureVisible,
    retryCopied: copiedIconVisible(),
    errorCleared: !alertText(),
    secretStillVisible: modalIncludes(modalSecretText()),
    copyCalls,
  });
  unmount();
  return snapshot;
}

async function runStaleAfterCloseScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Pending Key');
  installClipboardMock('defer');
  click(modalCopyButton());
  await nextTick();
  closeModal();
  await waitFor(() => assert(!createdKeyModal(), 'Modal did not close'));
  activeCopy?.resolve();
  await nextTick();
  const snapshot = baseSnapshot({
    modalClosed: !createdKeyModal(),
    staleCompletionDidNotReopenModal: !bodyIncludes('op_live_pending_secret'),
    noErrorAfterStaleCompletion: !alertText(),
  });
  unmount();
  return snapshot;
}

async function runStaleAfterReplacementScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Pending Key');
  installClipboardMock('defer');
  click(modalCopyButton());
  await nextTick();
  closeModal();
  await waitFor(() => assert(!createdKeyModal(), 'Modal did not close before rotation'));
  await rotateExistingKey();
  const staleCopy = activeCopy;
  const newSecret = modalSecretText();
  staleCopy?.resolve();
  await nextTick();
  const snapshot = baseSnapshot({
    newSecretVisible: modalIncludes(newSecret),
    staleCopyDidNotMarkNewKeyCopied: !copiedIconVisible() && copyIconVisible(),
    staleCopyDidNotOverwriteCopiedText:
      copiedTexts.length > 0 && copiedTexts[copiedTexts.length - 1] === 'op_live_pending_secret',
  });
  unmount();
  return snapshot;
}

async function runStaleAfterTenantSwitchScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Pending Key');
  installClipboardMock('defer');
  click(modalCopyButton());
  await nextTick();
  const staleCopy = activeCopy;
  const switched = controls.auth?.setCurrentEstablishment(tenantB) === true;
  await waitFor(() => assert(!createdKeyModal(), 'Modal did not close after tenant switch'));
  await waitFor(() => assert(controls.auth?.currentEstablishment?.establishment_id === tenantB.establishment_id, 'Tenant did not switch'));
  const timersBeforeStaleCompletion = activeCopyResetTimerCount();
  staleCopy?.resolve();
  await nextTick();
  const snapshot = baseSnapshot({
    switchedTenant: switched,
    modalClosedByTenantSwitch: !createdKeyModal(),
    oldSecretGone: !bodyIncludes('op_live_pending_secret'),
    staleCompletionDidNotSetCopied: !copiedIconVisible(),
    noResetTimerScheduledForStaleCopy:
      timersBeforeStaleCompletion === 0 && activeCopyResetTimerCount() === 0,
  });
  unmount();
  return snapshot;
}

async function runStaleAfterUnmountScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Pending Key');
  installClipboardMock('defer');
  click(modalCopyButton());
  await nextTick();
  const staleCopy = activeCopy;
  const timersBeforeUnmount = activeCopyResetTimerCount();
  unmount();
  staleCopy?.resolve();
  await nextTick();
  return baseSnapshot({
    unmounted: !createdKeyModal(),
    staleCompletionAfterUnmountSafe: unhandledRejections.length === 0 && windowErrors.length === 0,
    noResetTimerScheduledAfterUnmount:
      timersBeforeUnmount === 0 && activeCopyResetTimerCount() === 0,
    noMountedModalAfterStaleCompletion: !createdKeyModal(),
  });
}

async function runTimerOwnershipScenario() {
  resetScenario();
  render();
  await waitForReady();
  await createKey('Timer Key');
  installClipboardMock('resolve');
  click(modalCopyButton());
  await waitFor(() => assert(copiedIconVisible(), 'Initial copy success missing'));
  const oldTimerId = latestCopyResetTimerId();
  const oldCopyScheduledResetTimer = copyResetTimerActive(oldTimerId);
  closeModal();
  await waitFor(() => assert(!createdKeyModal(), 'Modal did not close before replacement'));
  await rotateExistingKey();
  const newSecret = modalSecretText();
  const newKeyInitiallyNotCopied = !copiedIconVisible() && copyIconVisible();
  installClipboardMock('resolve');
  click(modalCopyButton());
  await waitFor(() => assert(copiedIconVisible(), 'New copy success missing'));
  const newTimerId = latestCopyResetTimerId();
  const newCopyCopiedBeforeOldTimer = copiedIconVisible();
  runCopyResetTimer(oldTimerId);
  await nextTick();
  const snapshot = baseSnapshot({
    newSecretVisible: modalIncludes(newSecret),
    newKeyInitiallyNotCopied,
    oldCopyScheduledResetTimer,
    newCopyCopiedBeforeOldTimer,
    oldTimerDidNotClearNewCopiedState: copiedIconVisible(),
    newCopyTimerStillOwnedByNewKey: copyResetTimerActive(newTimerId),
  });
  unmount();
  return snapshot;
}

window.runApiKeyClipboardRegressionTest = async () => {
  const pending = await runPendingAndResolveScenario();
  const rejectedCopy = await runRejectedScenario();
  const unavailableClipboard = await runUnavailableScenario();
  const retryAfterFailure = await runRetryScenario();
  const staleAfterClose = await runStaleAfterCloseScenario();
  const staleAfterReplacement = await runStaleAfterReplacementScenario();
  const staleAfterTenantSwitch = await runStaleAfterTenantSwitchScenario();
  const staleAfterUnmount = await runStaleAfterUnmountScenario();
  const timerOwnership = await runTimerOwnershipScenario();
  restoreClipboardMock();
  return {
    apiMode: 'fake-api-key-clipboard-api',
    pendingNoCopied: pending.pendingNoCopied,
    resolveSuccess: pending.resolveSuccess,
    rejectedCopy,
    unavailableClipboard,
    retryAfterFailure,
    staleAfterClose,
    staleAfterReplacement,
    staleAfterTenantSwitch,
    staleAfterUnmount,
    timerOwnership,
    unexpectedRequests: allUnexpectedRequests,
  };
};
