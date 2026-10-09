import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';

function createResponse(status, body = { ok: true }) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 401 ? 'Unauthorized' : 'OK',
    json: async () => body,
    text: async () => (typeof body === 'string' ? body : JSON.stringify(body)),
    blob: async () => new Blob([typeof body === 'string' ? body : JSON.stringify(body)]),
    clone: () => createResponse(status, body),
  };
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((innerResolve, innerReject) => {
    resolve = innerResolve;
    reject = innerReject;
  });
  return { promise, resolve, reject };
}

function loadClient({ fetchImpl, initialToken = null } = {}) {
  const source = readFileSync(new URL('../src/api/client.ts', import.meta.url), 'utf8');
  const compiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  }).outputText;
  const storage = new Map();
  if (initialToken !== null) storage.set('access_token', initialToken);
  const logoutEvents = [];
  const module = { exports: {} };
  const context = {
    exports: module.exports,
    module,
    require: (specifier) => {
      if (specifier === '../config') {
        return {
          API_URL: 'https://api.example.test/api/v1',
          config: {
            accessTokenKey: 'access_token',
            tokenType: 'Bearer',
          },
        };
      }
      throw new Error(`Unexpected require: ${specifier}`);
    },
    localStorage: {
      getItem: (key) => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, String(value)),
      removeItem: (key) => storage.delete(key),
    },
    fetch: fetchImpl ?? (async () => createResponse(200)),
    URL,
    URLSearchParams,
    Headers,
    FormData,
    Blob,
    CustomEvent,
    window: {
      dispatchEvent: (event) => {
        logoutEvents.push(event.type);
      },
    },
  };
  context.globalThis = context;
  vm.runInNewContext(compiled, context, { filename: 'client.ts' });
  const loadService = (name) => {
    const serviceSource = readFileSync(new URL(`../src/api/services/${name}.ts`, import.meta.url), 'utf8');
    const serviceCompiled = ts.transpileModule(serviceSource, {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
    }).outputText;
    const serviceModule = { exports: {} };
    vm.runInNewContext(serviceCompiled, {
      ...context,
      module: serviceModule,
      exports: serviceModule.exports,
      require: (specifier) => specifier === '../client'
        ? module.exports
        : context.require(specifier === '../../config' ? '../config' : specifier),
    }, { filename: `${name}.ts` });
    return serviceModule.exports;
  };
  return { ...context.module.exports, logoutEvents, storage, loadService };
}

test('membership services use tenant users and the canonical response contracts', async () => {
  const requests = [];
  const client = loadClient({ initialToken: 'current', fetchImpl: async (url, options) => {
    requests.push({ path: new URL(url).pathname, method: options.method, body: options.body });
    return createResponse(200, { status: 'pending', invitation_id: 'inv-1' });
  } });
  const { establishmentsApi } = client.loadService('establishments');
  await establishmentsApi.listMembers('tenant-a');
  const pending = await establishmentsApi.inviteMember('tenant-a', 'new@example.test', 'operator');
  await establishmentsApi.updateMemberRole('tenant-a', 'user-b', 'viewer');
  await establishmentsApi.removeMember('tenant-a', 'user-b');
  assert.equal(pending.status, 'pending');
  assert.deepEqual(requests, [
    { path: '/api/v1/establishments/tenant-a/users', method: 'GET', body: undefined },
    { path: '/api/v1/establishments/tenant-a/users', method: 'POST', body: JSON.stringify({ email: 'new@example.test', role: 'operator' }) },
    { path: '/api/v1/establishments/tenant-a/users/user-b', method: 'PATCH', body: JSON.stringify({ role: 'viewer' }) },
    { path: '/api/v1/establishments/tenant-a/users/user-b', method: 'DELETE', body: undefined },
  ]);
});

test('leads list supports omitted filters and still sends the tenant scope', async () => {
  let observed;
  const client = loadClient({
    initialToken: 'current',
    fetchImpl: async (url, options) => {
      observed = { url: new URL(url), method: options.method };
      return createResponse(200, { items: [], total: 0, page: 1, page_size: 100, pages: 0 });
    },
  });

  const { leadsApi } = client.loadService('leads');
  await leadsApi.list('tenant-a');

  assert.equal(observed.method, 'GET');
  assert.equal(observed.url.pathname, '/api/v1/leads');
  assert.equal(observed.url.searchParams.get('establishment_id'), 'tenant-a');
  assert.equal(observed.url.searchParams.has('status'), false);
  assert.equal(observed.url.searchParams.has('source'), false);
});

for (const [name, invoke, path] of [
  ['calls', (service) => service.callsApi.getRecordingContent('call-a'), '/calls/call-a/recording/content'],
  ['reports', (service) => service.reportsApi.exportCallsCsv({ establishment_id: 'tenant-a', days: 7 }), '/reports/calls.csv'],
]) {
  test(`${name} Blob download clears only its current session on 401`, async () => {
    const client = loadClient({ initialToken: 'current', fetchImpl: async () => createResponse(401) });
    await assert.rejects(invoke(client.loadService(name)), (error) => error.name === 'AuthError');
    assert.equal(client.tokenStorage.getAccessToken(), null);
    assert.deepEqual(client.logoutEvents, ['auth:logout']);
  });

  test(`${name} stale Blob 401 preserves a newer session`, async () => {
    const response = deferred();
    const client = loadClient({ initialToken: 'old', fetchImpl: async () => response.promise });
    const request = invoke(client.loadService(name));
    client.tokenStorage.setTokens('new');
    response.resolve(createResponse(401));
    await assert.rejects(request, (error) => error.name === 'AuthError');
    assert.equal(client.tokenStorage.getAccessToken(), 'new');
    assert.deepEqual(client.logoutEvents, []);
  });

  test(`${name} Blob download preserves bytes, endpoint and bearer authorization`, async () => {
    let observed;
    const client = loadClient({
      initialToken: 'current',
      fetchImpl: async (url, options) => {
        observed = { url: new URL(url), headers: new Headers(options.headers) };
        return createResponse(200, 'download-bytes');
      },
    });
    const blob = await invoke(client.loadService(name));
    assert.equal(await blob.text(), 'download-bytes');
    assert.equal(observed.url.pathname, `/api/v1${path}`);
    assert.equal(observed.headers.get('Authorization'), 'Bearer current');
    if (name === 'reports') {
      assert.equal(observed.url.searchParams.get('establishment_id'), 'tenant-a');
      assert.equal(observed.url.searchParams.get('days'), '7');
    }
  });
}

test('stale 401 from an old token does not clear a newer active session', async () => {
  const response = deferred();
  let requestAuthorization;
  const client = loadClient({
    initialToken: 'old-token',
    fetchImpl: async (_url, options) => {
      requestAuthorization = options.headers.get('Authorization');
      return response.promise;
    },
  });

  const request = client.apiClient.get('/me');
  client.tokenStorage.setTokens('new-token');
  response.resolve(createResponse(401, { detail: 'expired old token' }));

  await assert.rejects(request, (error) => error.name === 'AuthError' && error.status === 401);
  assert.equal(requestAuthorization, 'Bearer old-token');
  assert.equal(client.tokenStorage.getAccessToken(), 'new-token');
  assert.deepEqual(client.logoutEvents, []);
});

test('401 for the current token clears storage and dispatches logout', async () => {
  const client = loadClient({
    initialToken: 'current-token',
    fetchImpl: async () => createResponse(401, { detail: 'expired current token' }),
  });

  await assert.rejects(
    client.apiClient.get('/me'),
    (error) => error.name === 'AuthError' && error.status === 401
  );
  assert.equal(client.tokenStorage.getAccessToken(), null);
  assert.deepEqual(client.logoutEvents, ['auth:logout']);
});

test('401 from a request started with no token does not clear a newer login', async () => {
  const response = deferred();
  const client = loadClient({
    fetchImpl: async () => response.promise,
  });

  const request = client.apiClient.get('/me');
  client.tokenStorage.setTokens('new-token');
  response.resolve(createResponse(401, { detail: 'anonymous request rejected' }));

  await assert.rejects(request, (error) => error.name === 'AuthError' && error.status === 401);
  assert.equal(client.tokenStorage.getAccessToken(), 'new-token');
  assert.deepEqual(client.logoutEvents, []);
});

test('skipAuth 401 does not log out the active session', async () => {
  const client = loadClient({
    initialToken: 'current-token',
    fetchImpl: async () => createResponse(401, { detail: 'public endpoint denied' }),
  });

  await assert.rejects(
    client.apiClient.get('/public', { skipAuth: true }),
    (error) => error.name === 'ApiError' && error.status === 401
  );
  assert.equal(client.tokenStorage.getAccessToken(), 'current-token');
  assert.deepEqual(client.logoutEvents, []);
});

test('successful authenticated requests still return parsed JSON with bearer token', async () => {
  let requestAuthorization;
  const client = loadClient({
    initialToken: 'current-token',
    fetchImpl: async (_url, options) => {
      requestAuthorization = options.headers.get('Authorization');
      return createResponse(200, { user: 'ok' });
    },
  });

  assert.deepEqual(await client.apiClient.get('/me'), { user: 'ok' });
  assert.equal(requestAuthorization, 'Bearer current-token');
  assert.equal(client.tokenStorage.getAccessToken(), 'current-token');
  assert.deepEqual(client.logoutEvents, []);
});

test('Blob failures retain HTTP status when an upstream error body is plain text', async () => {
  const client = loadClient({
    initialToken: 'current',
    fetchImpl: async () => new Response('upstream unavailable', { status: 503 }),
  });
  await assert.rejects(
    client.apiClient.getBlob('/reports/calls.csv'),
    (error) => error.name === 'ApiError' && error.status === 503 && error.data === 'upstream unavailable'
  );
  assert.equal(client.tokenStorage.getAccessToken(), 'current');
  assert.deepEqual(client.logoutEvents, []);
});
