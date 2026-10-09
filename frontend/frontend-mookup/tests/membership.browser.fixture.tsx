import React, { useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider, useAuth } from '../src/contexts';
import EstablishmentMembers from '../src/pages/establishments/EstablishmentMembers';
import type { EstablishmentMembership } from '../src/api/types';

type Role = 'admin' | 'operator' | 'viewer';

type Member = {
  id: string;
  email: string;
  display_name?: string;
  is_active: boolean;
  created_at: string;
  establishment_id: string;
  role: Role;
};

type Mode =
  | 'add-existing'
  | 'pending-invite'
  | 'add-failure'
  | 'role-success'
  | 'role-failure'
  | 'viewer-read-only'
  | 'superuser-viewer'
  | 'superuser-no-memberships'
  | 'remove-member'
  | 'last-admin-role-failure'
  | 'last-admin-remove-failure'
  | 'self-refresh-failure'
  | 'own-removal-refresh-failure'
  | 'mismatched-tenant';

type ScenarioSnapshot = Record<string, unknown> & {
  unhandledRejections: number;
};

declare global {
  interface Window {
    runMembershipRegressionTest?: () => Promise<{
      apiMode: 'fake-controlled-api';
      addExisting: ScenarioSnapshot;
      pendingInvite: ScenarioSnapshot;
      addFailure: ScenarioSnapshot;
      roleSuccess: ScenarioSnapshot;
      roleFailure: ScenarioSnapshot;
      viewerReadOnly: ScenarioSnapshot;
      superuserViewer: ScenarioSnapshot;
      superuserNoMemberships: ScenarioSnapshot;
      removeMember: ScenarioSnapshot;
      removeCancel: ScenarioSnapshot;
      selfDemoteCancel: ScenarioSnapshot;
      selfRefreshFailure: ScenarioSnapshot;
      ownRemovalRefreshFailure: ScenarioSnapshot;
      lastAdminRoleFailure: ScenarioSnapshot;
      lastAdminRemoveFailure: ScenarioSnapshot;
      mismatchedTenant: ScenarioSnapshot;
      unexpectedRequests: string[];
    }>;
    renderMembershipScreenshotSubject?: () => Promise<void>;
    renderGlobalMembershipScreenshotSubject?: () => Promise<void>;
  }
}

const estAAdmin: EstablishmentMembership = {
  establishment_id: 'est-a',
  establishment_name: 'Establishment A',
  role: 'admin',
};

const estAViewer: EstablishmentMembership = {
  ...estAAdmin,
  role: 'viewer',
};

const estBAdmin: EstablishmentMembership = {
  establishment_id: 'est-b',
  establishment_name: 'Establishment B',
  role: 'admin',
};

const selfAdmin: Member = {
  id: 'user-self',
  email: 'admin@example.com',
  display_name: 'Admin User',
  is_active: true,
  created_at: '2026-09-05T00:00:00.000Z',
  establishment_id: estAAdmin.establishment_id,
  role: 'admin',
};

const initialViewer: Member = {
  id: 'user-viewer',
  email: 'viewer@example.com',
  display_name: 'Viewer User',
  is_active: true,
  created_at: '2026-09-05T00:00:00.000Z',
  establishment_id: estAAdmin.establishment_id,
  role: 'operator',
};

const existingMember: Member = {
  id: 'user-existing',
  email: 'existing.member@example.com',
  display_name: 'Existing Member',
  is_active: true,
  created_at: '2026-09-05T00:00:00.000Z',
  establishment_id: estAAdmin.establishment_id,
  role: 'operator',
};

const controls: {
  auth?: ReturnType<typeof useAuth>;
  path: string;
} = { path: '/establishments/est-a/members' };

let root: Root | null = null;
let queryClient: QueryClient | null = null;
let mode: Mode = 'add-existing';
let selectedMembership: EstablishmentMembership = estAAdmin;
let routePath = '/establishments/est-a/members';
let members: Member[] = [];
let authMemberships: EstablishmentMembership[] = [estAAdmin, estBAdmin];
let usersGet = 0;
let establishmentGet = 0;
let meRequests = 0;
let posts = 0;
let patches = 0;
let deletes = 0;
let lastPostBody: unknown = null;
let lastPatchBody: unknown = null;
let authFailuresRemaining = 0;
let confirmResult = true;
let confirmMessages: string[] = [];
let unexpectedRequests: string[] = [];
let allUnexpectedRequests: string[] = [];
let unhandledRejections: unknown[] = [];
let originalConfirm: typeof window.confirm | null = null;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    statusText: status >= 200 && status < 300 ? 'OK' : 'Error',
    headers: { 'Content-Type': 'application/json' },
  });
}

function authResponse(): Response {
  if (authFailuresRemaining > 0) {
    authFailuresRemaining -= 1;
    return jsonResponse({ detail: 'refresh failed' }, 500);
  }
  return jsonResponse({
    user: {
      id: selfAdmin.id,
      email: selfAdmin.email,
      display_name: selfAdmin.display_name,
      is_active: true,
      is_superuser: mode === 'superuser-viewer' || mode === 'superuser-no-memberships',
      default_establishment_id: estAAdmin.establishment_id,
      created_at: '2026-09-05T00:00:00.000Z',
    },
    memberships: authMemberships,
  });
}

function resetScenario(nextMode: Mode, options: {
  currentMembership?: EstablishmentMembership;
  path?: string;
  initialMembers?: Member[];
  authMemberships?: EstablishmentMembership[];
  authFailureCount?: number;
  confirmResult?: boolean;
  storeCurrentTenant?: boolean;
} = {}) {
  unmount();
  queryClient = null;
  mode = nextMode;
  selectedMembership = options.currentMembership ?? estAAdmin;
  routePath = options.path ?? '/establishments/est-a/members';
  members = options.initialMembers?.map((member) => ({ ...member })) ?? [
    { ...selfAdmin },
    { ...initialViewer },
  ];
  authMemberships = options.authMemberships ?? (selectedMembership.establishment_id === estBAdmin.establishment_id
    ? [estAAdmin, estBAdmin]
    : [
        selectedMembership.role === 'viewer' ? estAViewer : estAAdmin,
        estBAdmin,
      ]);
  usersGet = 0;
  establishmentGet = 0;
  meRequests = 0;
  posts = 0;
  patches = 0;
  deletes = 0;
  lastPostBody = null;
  lastPatchBody = null;
  authFailuresRemaining = options.authFailureCount ?? 0;
  confirmResult = options.confirmResult ?? true;
  confirmMessages = [];
  unexpectedRequests = [];
  unhandledRejections = [];
  controls.auth = undefined;
  controls.path = routePath;
  window.removeEventListener('unhandledrejection', captureUnhandledRejection);
  window.addEventListener('unhandledrejection', captureUnhandledRejection);
  window.localStorage.clear();
  window.localStorage.setItem('access_token', 'membership-admin-token');
  if (options.storeCurrentTenant !== false) {
    window.localStorage.setItem('current_establishment_id', selectedMembership.establishment_id);
  }
  installConfirmMock();
  installFetchMock();
}

function installConfirmMock() {
  if (!originalConfirm) originalConfirm = window.confirm;
  window.confirm = (message?: string) => {
    confirmMessages.push(message ?? '');
    return confirmResult;
  };
}

function restoreConfirmMock() {
  if (originalConfirm) window.confirm = originalConfirm;
  originalConfirm = null;
}

function captureUnhandledRejection(event: PromiseRejectionEvent) {
  unhandledRejections.push(event.reason);
  event.preventDefault();
}

function installFetchMock() {
  window.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (url.pathname === '/api/v1/auth/me') {
      meRequests += 1;
      return authResponse();
    }

    const establishmentDetail = url.pathname.match(/^\/api\/v1\/establishments\/([^/]+)$/);
    if (establishmentDetail && request.method === 'GET') {
      establishmentGet += 1;
      return jsonResponse({
        id: establishmentDetail[1],
        name: establishmentDetail[1] === estAAdmin.establishment_id ? 'Establishment A' : 'Unknown establishment',
        slug: establishmentDetail[1],
        timezone: 'America/Sao_Paulo',
        is_active: true,
        created_at: '2026-09-05T00:00:00.000Z',
      });
    }

    const usersCollection = url.pathname.match(/^\/api\/v1\/establishments\/([^/]+)\/users$/);
    if (usersCollection) {
      const establishmentId = usersCollection[1];
      if (request.method === 'GET') {
        usersGet += 1;
        return jsonResponse(members.filter((member) => member.establishment_id === establishmentId));
      }
      if (request.method === 'POST') {
        posts += 1;
        lastPostBody = await requestBody(request);
        if (mode === 'add-failure') return jsonResponse({ detail: 'add failed' }, 500);
        if (mode === 'pending-invite') {
          return jsonResponse({ invitation_id: 'invite-pending-1', status: 'pending' }, 201);
        }
        members = [...members, { ...existingMember, role: (lastPostBody as { role?: Role }).role ?? 'viewer' }];
        return jsonResponse({ invitation_id: 'invite-added-1', status: 'added' }, 201);
      }
    }

    const userMember = url.pathname.match(/^\/api\/v1\/establishments\/([^/]+)\/users\/([^/]+)$/);
    if (userMember) {
      const establishmentId = userMember[1];
      const userId = userMember[2];
      if (request.method === 'PATCH') {
        patches += 1;
        lastPatchBody = await requestBody(request);
        if (mode === 'role-failure') return jsonResponse({ detail: 'role update failed' }, 500);
        if (mode === 'last-admin-role-failure') {
          return jsonResponse({ detail: 'last administrator cannot be demoted' }, 409);
        }
        const role = (lastPatchBody as { role?: Role }).role ?? 'viewer';
        members = members.map((member) =>
          member.id === userId && member.establishment_id === establishmentId
            ? { ...member, role }
            : member
        );
        if (userId === selfAdmin.id) {
          authMemberships = authMemberships.map((membership) =>
            membership.establishment_id === establishmentId
              ? { ...membership, role }
              : membership
          );
          if (mode === 'self-refresh-failure') authFailuresRemaining = 1;
        }
        return jsonResponse({
          establishment_id: establishmentId,
          establishment_name: 'Establishment A',
          role,
        });
      }
      if (request.method === 'DELETE') {
        deletes += 1;
        if (mode === 'last-admin-remove-failure') {
          return jsonResponse({ detail: 'last administrator cannot be removed' }, 409);
        }
        members = members.filter((member) => !(member.id === userId && member.establishment_id === establishmentId));
        if (userId === selfAdmin.id) {
          authMemberships = authMemberships.filter(
            (membership) => membership.establishment_id !== establishmentId
          );
          if (mode === 'own-removal-refresh-failure') authFailuresRemaining = 1;
        }
        return jsonResponse({ message: 'Membership removed' });
      }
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
      <MemoryRouter initialEntries={[routePath]}>
        <AuthProvider>
          <HarnessControls />
          <Routes>
            <Route path="/establishments/:id/members" element={<EstablishmentMembers />} />
            <Route path="/dashboard" element={<div data-testid="dashboard">Dashboard</div>} />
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

async function waitForReadyMembers() {
  await waitFor(() => {
    assert(controls.auth?.currentEstablishment?.establishment_id, 'Auth not loaded');
    assert(bodyHas('Members'), 'Members page heading missing');
    assert(optionalRow(selfAdmin.email), 'Initial member list not rendered');
  });
}

async function waitForRenderedMembers() {
  await waitFor(() => {
    assert(bodyHas('Members'), 'Members page heading missing');
    assert(optionalRow(selfAdmin.email), 'Initial member list not rendered');
  });
}

function text() {
  return document.body.textContent ?? '';
}

function bodyHas(...words: string[]) {
  const lower = text().toLowerCase();
  return words.every((word) => lower.includes(word.toLowerCase()));
}

function bodyIncludes(value: string) {
  return text().toLowerCase().includes(value.toLowerCase());
}

function rowFor(email: string): HTMLElement {
  const row = document.querySelector<HTMLElement>(`[aria-label="Member ${email}"]`);
  assert(row, `Member row missing: ${email}`);
  return row;
}

function optionalRow(email: string): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[aria-label="Member ${email}"]`);
}

function fieldByLabel<T extends HTMLInputElement | HTMLSelectElement>(labelText: string): T {
  const labels = [...document.querySelectorAll<HTMLLabelElement>('label')];
  const label = labels.find((candidate) => candidate.textContent?.trim().toLowerCase() === labelText.toLowerCase());
  assert(label, `Label missing: ${labelText}`);
  const control = label.htmlFor
    ? document.getElementById(label.htmlFor)
    : label.querySelector('input,select');
  assert(control, `Control missing for label: ${labelText}`);
  return control as T;
}

function roleSelectFor(email: string): HTMLSelectElement {
  return fieldByLabel<HTMLSelectElement>(`Role for ${email}`);
}

function buttonInRow(email: string, name: string): HTMLButtonElement {
  const button = [...rowFor(email).querySelectorAll<HTMLButtonElement>('button')]
    .find((candidate) => candidate.textContent?.trim().toLowerCase() === name.toLowerCase());
  assert(button, `Button ${name} missing for ${email}`);
  return button;
}

function optionalButtonInRow(email: string, name: string): HTMLButtonElement | null {
  return [...(optionalRow(email)?.querySelectorAll<HTMLButtonElement>('button') ?? [])]
    .find((candidate) => candidate.textContent?.trim().toLowerCase() === name.toLowerCase()) ?? null;
}

function pageButton(name: string): HTMLButtonElement {
  const button = [...document.querySelectorAll<HTMLButtonElement>('button')]
    .find((candidate) => candidate.textContent?.trim().toLowerCase() === name.toLowerCase());
  assert(button, `Button missing: ${name}`);
  return button;
}

function optionalPageButton(name: string): HTMLButtonElement | null {
  return [...document.querySelectorAll<HTMLButtonElement>('button')]
    .find((candidate) => candidate.textContent?.trim().toLowerCase() === name.toLowerCase()) ?? null;
}

function setInputValue(input: HTMLInputElement, value: string) {
  const valueSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  assert(valueSetter, 'Input value setter missing');
  valueSetter.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

function setSelectValue(select: HTMLSelectElement, value: string) {
  const valueSetter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')?.set;
  assert(valueSetter, 'Select value setter missing');
  valueSetter.call(select, value);
  select.dispatchEvent(new Event('change', { bubbles: true }));
}

function click(element: HTMLElement) {
  element.dispatchEvent(new MouseEvent('click', { bubbles: true }));
}

function submitAddMember(email: string, role: Role) {
  setInputValue(fieldByLabel<HTMLInputElement>('Email'), email);
  setSelectValue(fieldByLabel<HTMLSelectElement>('Initial role'), role);
  click(pageButton('Add member'));
}

function hasError() {
  return Boolean(document.querySelector('[role="alert"]')) || bodyHas('failed', 'error');
}

function disabledOrMissing(element: HTMLButtonElement | HTMLSelectElement | null) {
  return !element || element.disabled || element.getAttribute('aria-disabled') === 'true';
}

function enabled(element: HTMLButtonElement | HTMLSelectElement | null) {
  return Boolean(element && !element.disabled && element.getAttribute('aria-disabled') !== 'true');
}

function baseSnapshot(extra: Record<string, unknown> = {}): ScenarioSnapshot {
  return {
    unhandledRejections: unhandledRejections.length,
    ...extra,
  };
}

async function runAddExistingScenario(): Promise<ScenarioSnapshot> {
  resetScenario('add-existing');
  render();
  await waitForReadyMembers();
  await waitFor(() => assert(usersGet === 1, 'Initial users GET missing'));
  submitAddMember(existingMember.email, 'operator');
  await waitFor(() => assert(posts === 1, 'Add member POST missing'));
  await waitFor(() => assert(usersGet === 2, 'Added member list was not refetched'));
  await waitFor(() => assert(Boolean(optionalRow(existingMember.email)), 'Added member row missing'));
  const snapshot = baseSnapshot({
    usersGet,
    posts,
    postBody: lastPostBody,
    hasMemberRow: Boolean(optionalRow(existingMember.email)),
    status: bodyHas(`${existingMember.email} added to this establishment.`) ? 'added' : 'missing-notice',
  });
  unmount();
  return snapshot;
}

async function runPendingInviteScenario(): Promise<ScenarioSnapshot> {
  resetScenario('pending-invite');
  render();
  await waitForReadyMembers();
  submitAddMember('pending.member@example.com', 'viewer');
  await waitFor(() => assert(posts === 1, 'Pending invitation POST missing'));
  await waitFor(() => assert(usersGet === 2, 'Pending invitation list was not refetched'));
  await waitFor(() => assert(bodyHas('pending'), 'Pending invitation notice missing'));
  const lower = text().toLowerCase();
  const snapshot = baseSnapshot({
    usersGet,
    posts,
    postBody: lastPostBody,
    status: 'pending',
    noticeSaysPending: lower.includes('pending'),
    noticeDisclosesNoEmail:
      lower.includes('no email') ||
      lower.includes('email delivery') ||
      lower.includes('not sent') ||
      lower.includes('unsupported'),
  });
  unmount();
  return snapshot;
}

async function runAddFailureScenario(): Promise<ScenarioSnapshot> {
  resetScenario('add-failure');
  render();
  await waitForReadyMembers();
  submitAddMember('failing.member@example.com', 'admin');
  await waitFor(() => assert(posts === 1, 'Failing add POST missing'));
  await waitFor(() => assert(hasError(), 'Add failure message missing'));
  const snapshot = baseSnapshot({
    usersGet,
    posts,
    emailValue: fieldByLabel<HTMLInputElement>('Email').value,
    roleValue: fieldByLabel<HTMLSelectElement>('Initial role').value,
    hasError: hasError(),
  });
  unmount();
  return snapshot;
}

async function runRoleSuccessScenario(): Promise<ScenarioSnapshot> {
  resetScenario('role-success');
  render();
  await waitForReadyMembers();
  const roleSelect = roleSelectFor(initialViewer.email);
  setSelectValue(roleSelect, 'viewer');
  click(buttonInRow(initialViewer.email, 'Save role'));
  await waitFor(() => assert(patches === 1, 'Role PATCH missing'));
  await waitFor(() => assert(usersGet === 2, 'Role update list was not refetched'));
  await waitFor(() => assert(roleSelectFor(initialViewer.email).value === 'viewer', 'Role did not update'));
  const snapshot = baseSnapshot({
    usersGet,
    patches,
    patchBody: lastPatchBody,
    rowRole: roleSelectFor(initialViewer.email).value,
  });
  unmount();
  return snapshot;
}

async function runRoleFailureScenario(): Promise<ScenarioSnapshot> {
  resetScenario('role-failure');
  render();
  await waitForReadyMembers();
  setSelectValue(roleSelectFor(initialViewer.email), 'admin');
  click(buttonInRow(initialViewer.email, 'Save role'));
  await waitFor(() => assert(patches === 1, 'Failing role PATCH missing'));
  await waitFor(() => assert(hasError(), 'Role failure message missing'));
  const snapshot = baseSnapshot({
    usersGet,
    patches,
    patchBody: lastPatchBody,
    hasError: hasError(),
    stillRendered: Boolean(optionalRow(initialViewer.email)),
  });
  unmount();
  return snapshot;
}

async function runViewerReadOnlyScenario(): Promise<ScenarioSnapshot> {
  resetScenario('viewer-read-only', { currentMembership: estAViewer });
  render();
  await waitForReadyMembers();
  await waitFor(() => assert(usersGet === 1, 'Viewer member list GET missing'));
  const addButton = optionalPageButton('Add member');
  const saveButton = optionalButtonInRow(initialViewer.email, 'Save role');
  const removeButton = optionalButtonInRow(initialViewer.email, 'Remove member');
  const snapshot = baseSnapshot({
    usersGet,
    posts,
    patches,
    deletes,
    addDisabledOrMissing: disabledOrMissing(addButton),
    saveDisabledOrMissing: disabledOrMissing(saveButton),
    removeDisabledOrMissing: disabledOrMissing(removeButton),
  });
  unmount();
  return snapshot;
}

async function runSuperuserViewerScenario(): Promise<ScenarioSnapshot> {
  resetScenario('superuser-viewer', { currentMembership: estAViewer });
  render();
  await waitForReadyMembers();
  await waitFor(() => assert(usersGet === 1, 'Superuser member list GET missing'));
  setSelectValue(roleSelectFor(initialViewer.email), 'viewer');
  const snapshot = baseSnapshot({
    usersGet,
    posts,
    patches,
    deletes,
    addEnabled: enabled(optionalPageButton('Add member')),
    saveEnabledAfterRoleChange: enabled(optionalButtonInRow(initialViewer.email, 'Save role')),
    removeEnabled: enabled(optionalButtonInRow(initialViewer.email, 'Remove member')),
  });
  unmount();
  return snapshot;
}

async function runSuperuserNoMembershipsScenario(): Promise<ScenarioSnapshot> {
  resetScenario('superuser-no-memberships', {
    authMemberships: [],
    storeCurrentTenant: false,
  });
  render();
  await waitForRenderedMembers();
  await waitFor(() => assert(establishmentGet === 1, 'Global admin establishment identity GET missing'));
  await waitFor(() => assert(usersGet === 1, 'Global admin member list GET missing'));
  await waitFor(() => assert(bodyIncludes('Global administration'), 'Global administration warning missing'));
  assert(!controls.auth?.currentEstablishment, 'Global admin route synthesized a selected tenant');
  assert(
    !window.localStorage.getItem('current_establishment_id'),
    'Global admin route persisted a synthesized tenant selection'
  );
  setSelectValue(roleSelectFor(initialViewer.email), 'viewer');
  assert(enabled(optionalButtonInRow(initialViewer.email, 'Save role')), 'Global admin role save is not enabled');
  click(buttonInRow(initialViewer.email, 'Save role'));
  await waitFor(() => assert(patches === 1, 'Global admin role PATCH missing'));
  await waitFor(() => assert(usersGet === 2, 'Global admin role update list was not refetched'));
  const snapshot = baseSnapshot({
    establishmentGet,
    usersGet,
    posts,
    patches,
    patchBody: lastPatchBody,
    addEnabled: enabled(optionalPageButton('Add member')),
    saveEnabledAfterRoleChange: true,
    removeEnabled: enabled(optionalButtonInRow(initialViewer.email, 'Remove member')),
    globalWarning: bodyIncludes('Global administration'),
    selectedTenantSynthesized:
      Boolean(controls.auth?.currentEstablishment) ||
      Boolean(window.localStorage.getItem('current_establishment_id')),
  });
  unmount();
  return snapshot;
}

async function runRemoveMemberScenario(): Promise<ScenarioSnapshot> {
  resetScenario('remove-member');
  render();
  await waitForReadyMembers();
  click(buttonInRow(initialViewer.email, 'Remove member'));
  await waitFor(() => assert(deletes === 1, 'Remove member DELETE missing'));
  await waitFor(() => assert(usersGet === 2, 'Removal list was not refetched'));
  await waitFor(() => assert(!optionalRow(initialViewer.email), 'Removed member row still rendered'));
  const snapshot = baseSnapshot({
    usersGet,
    deletes,
    confirmMessages: confirmMessages.length,
    removedRowGone: !optionalRow(initialViewer.email),
    accountStillLoaded: controls.auth?.user?.email,
  });
  unmount();
  return snapshot;
}

async function runRemoveCancelScenario(): Promise<ScenarioSnapshot> {
  resetScenario('remove-member', { confirmResult: false });
  render();
  await waitForReadyMembers();
  click(buttonInRow(initialViewer.email, 'Remove member'));
  await nextTick();
  await nextTick();
  const snapshot = baseSnapshot({
    usersGet,
    deletes,
    confirmMessages: confirmMessages.length,
    rowStillRendered: Boolean(optionalRow(initialViewer.email)),
  });
  unmount();
  return snapshot;
}

async function runSelfDemoteCancelScenario(): Promise<ScenarioSnapshot> {
  resetScenario('role-success', { confirmResult: false });
  render();
  await waitForReadyMembers();
  setSelectValue(roleSelectFor(selfAdmin.email), 'viewer');
  click(buttonInRow(selfAdmin.email, 'Save role'));
  await nextTick();
  await nextTick();
  const snapshot = baseSnapshot({
    usersGet,
    patches,
    confirmMessages: confirmMessages.length,
    rowStillAdmin: rowFor(selfAdmin.email).querySelector('.tag')?.textContent === 'admin',
  });
  unmount();
  return snapshot;
}

async function runSelfRefreshFailureScenario(): Promise<ScenarioSnapshot> {
  resetScenario('self-refresh-failure');
  render();
  await waitForReadyMembers();
  setSelectValue(roleSelectFor(selfAdmin.email), 'viewer');
  click(buttonInRow(selfAdmin.email, 'Save role'));
  await waitFor(() => assert(patches === 1, 'Self role PATCH missing'));
  await waitFor(() => {
    assert(bodyIncludes('Your membership changed, but access refresh failed.'), 'Self-refresh failure text missing');
    assert(optionalPageButton('Refresh access'), 'Self-refresh retry button missing');
  });
  const patchesAfterFailure = patches;
  const postsAfterFailure = posts;
  const deletesAfterFailure = deletes;
  const controlsFrozen =
    disabledOrMissing(optionalPageButton('Add member')) &&
    disabledOrMissing(optionalButtonInRow(initialViewer.email, 'Save role')) &&
    disabledOrMissing(optionalButtonInRow(initialViewer.email, 'Remove member'));
  const retryButton = optionalPageButton('Refresh access') ?? optionalPageButton('Retry Refresh access');
  assert(retryButton, 'Refresh access retry button missing');
  click(retryButton);
  await waitFor(() => assert(controls.auth?.currentEstablishment?.role === 'viewer', 'Refresh retry did not update role'));
  await waitFor(() => assert(usersGet >= 2, `Self role update list was not refetched: ${usersGet}`));
  const snapshot = baseSnapshot({
    memberListRefetched: usersGet >= 2,
    patches,
    patchBody: lastPatchBody,
    meRequestsAtLeast: meRequests >= 3,
    controlsFrozen,
    retryDidNotRepeatWrite:
      patches === patchesAfterFailure &&
      posts === postsAfterFailure &&
      deletes === deletesAfterFailure,
    finalRole: controls.auth?.currentEstablishment?.role,
  });
  unmount();
  return snapshot;
}

async function runOwnRemovalRefreshFailureScenario(): Promise<ScenarioSnapshot> {
  resetScenario('own-removal-refresh-failure');
  render();
  await waitForReadyMembers();
  click(buttonInRow(selfAdmin.email, 'Remove member'));
  await waitFor(() => assert(deletes === 1, 'Self removal DELETE missing'));
  await waitFor(() => {
    assert(bodyIncludes('Your membership changed, but access refresh failed.'), 'Own-removal refresh failure text missing');
    assert(optionalPageButton('Refresh access'), 'Own-removal Refresh access retry button missing');
  });
  const deletesAfterFailure = deletes;
  const patchesAfterFailure = patches;
  const postsAfterFailure = posts;
  const controlsFrozen =
    disabledOrMissing(optionalPageButton('Add member')) &&
    disabledOrMissing(optionalButtonInRow(initialViewer.email, 'Save role')) &&
    disabledOrMissing(optionalButtonInRow(initialViewer.email, 'Remove member'));
  const retryButton = optionalPageButton('Refresh access') ?? optionalPageButton('Retry Refresh access');
  assert(retryButton, 'Own-removal Refresh access retry button missing');
  click(retryButton);
  await waitFor(() =>
    assert(
      !controls.auth?.user?.establishments.some((membership) => membership.establishment_id === estAAdmin.establishment_id),
      'Refresh retry did not remove current membership from auth'
    )
  );
  await waitFor(() => assert(usersGet >= 2, `Own removal list was not refetched: ${usersGet}`));
  const snapshot = baseSnapshot({
    memberListRefetched: usersGet >= 2,
    deletes,
    meRequestsAtLeast: meRequests >= 3,
    currentMembershipRemovedFromAuth:
      !controls.auth?.user?.establishments.some((membership) => membership.establishment_id === estAAdmin.establishment_id),
    controlsFrozen,
    retryDidNotRepeatDelete:
      deletes === deletesAfterFailure &&
      patches === patchesAfterFailure &&
      posts === postsAfterFailure,
  });
  unmount();
  return snapshot;
}

async function runLastAdminRoleFailureScenario(): Promise<ScenarioSnapshot> {
  resetScenario('last-admin-role-failure', { initialMembers: [{ ...selfAdmin }] });
  render();
  await waitForReadyMembers();
  setSelectValue(roleSelectFor(selfAdmin.email), 'viewer');
  click(buttonInRow(selfAdmin.email, 'Save role'));
  await waitFor(() => assert(patches === 1, 'Last-admin role PATCH missing'));
  await waitFor(() => assert(hasError(), 'Last-admin role failure missing'));
  const snapshot = baseSnapshot({
    usersGet,
    patches,
    patchBody: lastPatchBody,
    hasError: hasError(),
    rowStillAdmin: rowFor(selfAdmin.email).querySelector('.tag')?.textContent === 'admin',
    draftRolePreserved: roleSelectFor(selfAdmin.email).value === 'viewer',
  });
  unmount();
  return snapshot;
}

async function runLastAdminRemoveFailureScenario(): Promise<ScenarioSnapshot> {
  resetScenario('last-admin-remove-failure', { initialMembers: [{ ...selfAdmin }] });
  render();
  await waitForReadyMembers();
  click(buttonInRow(selfAdmin.email, 'Remove member'));
  await waitFor(() => assert(deletes === 1, 'Last-admin removal DELETE missing'));
  await waitFor(() => assert(hasError(), 'Last-admin removal failure missing'));
  const snapshot = baseSnapshot({
    usersGet,
    deletes,
    confirmMessages: confirmMessages.length,
    hasError: hasError(),
    rowStillRendered: Boolean(optionalRow(selfAdmin.email)),
  });
  unmount();
  return snapshot;
}

async function runMismatchedTenantScenario(): Promise<ScenarioSnapshot> {
  resetScenario('mismatched-tenant', {
    currentMembership: estAAdmin,
    path: '/establishments/est-b/members',
  });
  render();
  await waitFor(() => assert(meRequests === 1, 'Auth GET missing'));
  await nextTick();
  await nextTick();
  const snapshot = baseSnapshot({
    meRequests,
    establishmentGet,
    usersGet,
    writes: posts + patches + deletes,
    showsMismatch:
      bodyHas('select', 'establishment') ||
      bodyHas('active establishment') ||
      bodyHas('current workspace') ||
      bodyHas('mismatch'),
  });
  unmount();
  return snapshot;
}

window.runMembershipRegressionTest = async () => {
  try {
    allUnexpectedRequests = [];
    return {
      apiMode: 'fake-controlled-api',
      addExisting: await runAddExistingScenario(),
      pendingInvite: await runPendingInviteScenario(),
      addFailure: await runAddFailureScenario(),
      roleSuccess: await runRoleSuccessScenario(),
      roleFailure: await runRoleFailureScenario(),
      viewerReadOnly: await runViewerReadOnlyScenario(),
      superuserViewer: await runSuperuserViewerScenario(),
      superuserNoMemberships: await runSuperuserNoMembershipsScenario(),
      removeMember: await runRemoveMemberScenario(),
      removeCancel: await runRemoveCancelScenario(),
      selfDemoteCancel: await runSelfDemoteCancelScenario(),
      selfRefreshFailure: await runSelfRefreshFailureScenario(),
      ownRemovalRefreshFailure: await runOwnRemovalRefreshFailureScenario(),
      lastAdminRoleFailure: await runLastAdminRoleFailureScenario(),
      lastAdminRemoveFailure: await runLastAdminRemoveFailureScenario(),
      mismatchedTenant: await runMismatchedTenantScenario(),
      unexpectedRequests: allUnexpectedRequests,
    };
  } finally {
    unmount();
    restoreConfirmMock();
    window.removeEventListener('unhandledrejection', captureUnhandledRejection);
    window.localStorage.clear();
  }
};

window.renderMembershipScreenshotSubject = async () => {
  resetScenario('add-existing', {
    initialMembers: [
      { ...selfAdmin },
      { ...initialViewer },
      { ...existingMember },
    ],
  });
  render();
  await waitForReadyMembers();
  await waitFor(() => assert(Boolean(optionalRow(existingMember.email)), 'Screenshot member row missing'));
};

window.renderGlobalMembershipScreenshotSubject = async () => {
  resetScenario('superuser-no-memberships', {
    authMemberships: [],
    initialMembers: [
      { ...selfAdmin },
      { ...initialViewer },
      { ...existingMember },
    ],
    storeCurrentTenant: false,
  });
  render();
  await waitForRenderedMembers();
  await waitFor(() => assert(bodyIncludes('Global administration'), 'Global screenshot warning missing'));
};
