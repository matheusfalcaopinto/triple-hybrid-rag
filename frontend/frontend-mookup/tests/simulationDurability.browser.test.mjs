import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import net from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { promisify } from 'node:util';
import test from 'node:test';
import { createServer as createViteServer } from 'vite';
import { acquireBrowserTestLock, launchChromium } from './browser-runtime.mjs';

const execFileAsync = promisify(execFile);

const DEMO_EMAIL = 'admin@demo.opencall.example.com';
const DEMO_PASSWORD = 'DemoVoiceAgent#2026';
const DEMO_ESTABLISHMENT_ID = 'demo_est_aurora';
const DEMO_AGENT_ID = 'demo_agent_lia';

const repoRoot = resolve(new URL('../../..', import.meta.url).pathname);
const frontendDir = resolve(new URL('..', import.meta.url).pathname);
const backendDir = join(repoRoot, 'backend');
const backendPython = process.env.BACKEND_PYTHON || join(backendDir, '.venv/bin/python');

test(
  'agent simulator recovers lost create identity through the real API without redispatch',
  { timeout: 120_000 },
  async () => {
    const fixtureDir = await mkdtemp(join(process.env.TMPDIR || tmpdir(), 'opencall-simulation-'));
    const databasePath = join(fixtureDir, 'control-plane.db');
    const databaseUrl = `sqlite+aiosqlite:///${databasePath}`;
    const backendPort = await getFreePort();
    const frontendPort = await getFreePort();
    const backendBaseUrl = `http://127.0.0.1:${backendPort}`;
    const backendApiBaseUrl = `${backendBaseUrl}/api/v1`;
    const frontendBaseUrl = `http://127.0.0.1:${frontendPort}`;
    const controlToken = `simulation-browser-${crypto.randomUUID()}-${crypto.randomUUID()}`;
    const releaseBrowserLock = await acquireBrowserTestLock();

    let backendProcess;
    let frontendServer;
    let browser;
    const backendLogs = { stdout: '', stderr: '' };
    const previousViteApiBaseUrl = process.env.VITE_API_BASE_URL;
    const previousViteMockData = process.env.VITE_ENABLE_MOCK_DATA;

    try {
      await writeFile(databasePath, '');
      const backendEnv = makeBackendEnv({
        databaseUrl,
        frontendBaseUrl,
        fixtureDir,
        controlToken,
      });
      await runBackendCommand(['-m', 'alembic', 'upgrade', 'head'], backendEnv);
      await runBackendCommand(
        ['-m', 'control_plane.demo.cli', 'seed', '--database-url', databaseUrl],
        backendEnv
      );

      backendProcess = spawn(
        backendPython,
        [
          '-m',
          'uvicorn',
          'tests.simulation_browser_server:create_app',
          '--factory',
          '--host',
          '127.0.0.1',
          '--port',
          String(backendPort),
          '--log-level',
          'warning',
        ],
        {
          cwd: backendDir,
          env: backendEnv,
          stdio: ['ignore', 'pipe', 'pipe'],
        }
      );
      backendProcess.stdout.on('data', (chunk) => {
        backendLogs.stdout += chunk.toString();
      });
      backendProcess.stderr.on('data', (chunk) => {
        backendLogs.stderr += chunk.toString();
      });
      await waitForBackend(`${backendBaseUrl}/readyz`, backendLogs);

      const accessToken = await loginAndReturnToken(backendApiBaseUrl, DEMO_EMAIL);
      const api = makeApiClient(backendApiBaseUrl, accessToken);
      const me = await api('/auth/me');
      const agentB = await api(`/establishments/${DEMO_ESTABLISHMENT_ID}/agents`, {
        method: 'POST',
        body: JSON.stringify({
          name: 'Browser Simulator B',
          description: 'Created by simulator durability browser regression.',
        }),
      });

      process.env.VITE_API_BASE_URL = backendBaseUrl;
      process.env.VITE_ENABLE_MOCK_DATA = 'false';
      frontendServer = await createViteServer({
        root: frontendDir,
        configFile: join(frontendDir, 'vite.config.ts'),
        cacheDir: join(fixtureDir, '.vite-simulation-durability-cache'),
        logLevel: 'error',
        mode: 'test',
        envFile: false,
        define: {
          'import.meta.env.VITE_API_BASE_URL': JSON.stringify(backendBaseUrl),
          'import.meta.env.VITE_ENABLE_MOCK_DATA': JSON.stringify('false'),
        },
        server: {
          host: '127.0.0.1',
          port: frontendPort,
          strictPort: true,
          hmr: false,
        },
      });
      await frontendServer.listen();

      browser = await launchChromium();
      const page = await browser.newPage();
      await page.addInitScript(() => {
        window.__SIMULATION_RECOVERY_POLL_INTERVAL_MS__ = 25;
        window.__SIMULATION_RECOVERY_MAX_WAIT_MS__ = 5_000;
      });
      const pageErrors = [];
      const badConsole = [];
      page.on('pageerror', (error) => pageErrors.push(error.message));
      page.on('console', (message) => {
        if (message.type() === 'error') badConsole.push(message.text());
      });

      await page.goto(`${frontendBaseUrl}/login`, { waitUntil: 'domcontentloaded' });
      await page.evaluate(
        ({ token, establishmentId }) => {
          localStorage.setItem('access_token', token);
          localStorage.setItem('current_establishment_id', establishmentId);
        },
        { token: accessToken, establishmentId: DEMO_ESTABLISHMENT_ID }
      );

      const initialState = await getControlState(backendBaseUrl, controlToken);
      await page.goto(`${frontendBaseUrl}/agents/${agentB.id}/test`, {
        waitUntil: 'domcontentloaded',
      });
      await waitForBodyText(page, 'Browser Simulator B');

      const unknownCreateKey = crypto.randomUUID();
      await writeRecoveryRecord(page, {
        principalId: me.user.id,
        establishmentId: DEMO_ESTABLISHMENT_ID,
        record: {
          createKeys: { [agentB.id]: unknownCreateKey },
          simulationIds: {},
          pendingTurnKeys: {},
          retiredCreateKeys: {},
          retiredSimulationIds: {},
        },
      });
      await page.reload({ waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, 'Stored simulation request was not found');
      await sendTextTurn(page, 'This must not create a replacement simulation');
      await waitForBodyText(page, 'Stored simulation request was not found');
      assert.equal(
        (await getControlState(backendBaseUrl, controlToken)).create_dispatches,
        initialState.create_dispatches,
        '404 request-key recovery must not authorize replacement POST dispatch'
      );

      await page.getByRole('button', { name: 'New simulation' }).click();
      const retired = await readRecoveryRecord(page, me.user.id, DEMO_ESTABLISHMENT_ID);
      assert.deepEqual(
        retired.retiredCreateKeys[agentB.id],
        [unknownCreateKey],
        'explicit New simulation must retain old unresolved operation identity'
      );

      let expectedCreateDispatches = initialState.create_dispatches;
      let expectedTurnDispatches = initialState.turn_dispatches;

      await setControl(backendBaseUrl, controlToken, { hold_create: true });
      await spaNavigate(page, `/agents/${DEMO_AGENT_ID}/test`);
      await waitForBodyText(page, 'Lia');
      await sendTextTurn(page, 'Pending create SPA A');
      expectedCreateDispatches += 1;
      await waitForControlState(
        backendBaseUrl,
        controlToken,
        (state) => state.create_dispatches === expectedCreateDispatches
      );
      await spaNavigate(page, `/agents/${agentB.id}/test`);
      await waitForBodyText(page, 'Browser Simulator B');
      assert.doesNotMatch(
        await getBodyText(page),
        /Pending create SPA A|Simulation sim_/,
        'pending A create must not render stale state on agent B during SPA route change'
      );
      await setControl(backendBaseUrl, controlToken, { hold_create: false });
      await spaNavigate(page, `/agents/${DEMO_AGENT_ID}/test`);
      await waitForBodyText(page, 'Simulation sim_');
      assert.equal(
        (await getControlState(backendBaseUrl, controlToken)).create_dispatches,
        expectedCreateDispatches,
        'pending create A→B→A SPA recovery must not redispatch'
      );

      const tenantB = await api('/establishments', {
        method: 'POST',
        body: JSON.stringify({
          name: 'Simulator Durability Tenant B',
          timezone: 'America/Sao_Paulo',
          locale: 'pt-BR',
        }),
      });
      const storageBeforeTenantSwitch = await readRecoveryStorage(page);
      page.on('dialog', (dialog) => void dialog.accept());
      await page.getByRole('button', { name: /Refresh access/i }).click();
      await page.waitForFunction(
        (tenantId) => [...document.querySelectorAll('option')].some((option) => option.value === tenantId),
        tenantB.id
      );
      await page.locator('#active-establishment').selectOption(tenantB.id);
      await waitForPath(page, '/dashboard');
      const storageAfterTenantSwitch = await readRecoveryStorage(page);
      assert.deepEqual(
        storageAfterTenantSwitch,
        storageBeforeTenantSwitch,
        'same-principal tenant switch must retain old-tenant recovery storage'
      );
      await page.locator('#active-establishment').selectOption(DEMO_ESTABLISHMENT_ID);
      await waitForPath(page, '/dashboard');
      await spaNavigate(page, `/agents/${DEMO_AGENT_ID}/test`);
      await waitForBodyText(page, 'Simulation sim_');
      assert.equal(
        (await getControlState(backendBaseUrl, controlToken)).create_dispatches,
        expectedCreateDispatches,
        'returning to original tenant must recover existing simulation without redispatch'
      );

      await page.getByRole('button', { name: 'New simulation' }).click();
      let interceptedCreatePosts = 0;
      await page.route(`**/api/v1/agents/${DEMO_AGENT_ID}/simulations`, async (route) => {
        interceptedCreatePosts += 1;
        await route.fetch();
        await route.abort('failed');
      }, { times: 1 });

      await spaNavigate(page, `/agents/${DEMO_AGENT_ID}/test`);
      await waitForBodyText(page, 'Lia');
      await sendTextTurn(page, 'Lost create response A');
      expectedCreateDispatches += 1;
      await waitForControlState(
        backendBaseUrl,
        controlToken,
        (state) => state.create_dispatches === expectedCreateDispatches
      );
      await waitForBodyText(page, 'Simulator request failed');

      await spaNavigate(page, `/agents/${agentB.id}/test`);
      await waitForBodyText(page, 'Browser Simulator B');
      assert.doesNotMatch(
        await getBodyText(page),
        /Lost create response A|Simulation sim_/,
        'lost A create must not render stale state on agent B during SPA route change'
      );
      await spaNavigate(page, `/agents/${DEMO_AGENT_ID}/test`);
      await waitForBodyText(page, 'Simulation sim_');

      const recoveredState = await getControlState(backendBaseUrl, controlToken);
      assert.equal(interceptedCreatePosts, 1, 'browser should issue exactly one create POST');
      assert.equal(
        recoveredState.create_dispatches,
        expectedCreateDispatches,
        'A→B→A recovery must read by request key rather than dispatching a second create'
      );

      const storage = await readRecoveryStorage(page);
      const serializedStorage = JSON.stringify(storage);
      assert.ok(
        Object.keys(storage).every((key) => /^opencall\.simulationRecovery\.[0-9a-f]{64}$/.test(key)),
        'recovery storage must be scoped by a SHA256 principal+tenant key'
      );
      assert.doesNotMatch(
        serializedStorage,
        /admin@demo|Lost create response|This must not create|tool_arguments|tool_results|demo_admin/i,
        'recovery storage must not persist raw principal, text, or tool payload material'
      );

      await sendTextTurn(page, 'Recovered normal turn');
      await waitForBodyText(page, 'Simulated agent response to: Recovered normal turn');
      expectedTurnDispatches += 1;
      await waitForControlState(
        backendBaseUrl,
        controlToken,
        (state) => state.turn_dispatches === expectedTurnDispatches
      );

      await setControl(backendBaseUrl, controlToken, { hold_turn: true });
      await sendTextTurn(page, 'Pending turn SPA A');
      expectedTurnDispatches += 1;
      await waitForControlState(
        backendBaseUrl,
        controlToken,
        (state) => state.turn_dispatches === expectedTurnDispatches
      );
      await spaNavigate(page, `/agents/${agentB.id}/test`);
      await waitForBodyText(page, 'Browser Simulator B');
      assert.doesNotMatch(
        await getBodyText(page),
        /Pending turn SPA A|Simulated agent response to: Pending turn SPA A/,
        'pending A turn must not render stale state on agent B during SPA route change'
      );
      await setControl(backendBaseUrl, controlToken, { hold_turn: false });
      await spaNavigate(page, `/agents/${DEMO_AGENT_ID}/test`);
      await waitForBodyText(page, 'Simulated agent response to: Pending turn SPA A');
      assert.equal(
        (await getControlState(backendBaseUrl, controlToken)).turn_dispatches,
        expectedTurnDispatches,
        'pending turn A→B→A SPA recovery must poll/readback rather than redispatch'
      );

      await setControl(backendBaseUrl, controlToken, { hold_turn: true });
      await sendTextTurn(page, 'Retained unresolved old turn identity');
      expectedTurnDispatches += 1;
      await waitForControlState(
        backendBaseUrl,
        controlToken,
        (state) => state.turn_dispatches === expectedTurnDispatches
      );
      const beforeNewWithPendingTurn = await readRecoveryRecord(
        page,
        me.user.id,
        DEMO_ESTABLISHMENT_ID
      );
      const oldSimulationId = beforeNewWithPendingTurn.simulationIds[DEMO_AGENT_ID];
      const oldTurnKey = beforeNewWithPendingTurn.pendingTurnKeys[oldSimulationId];
      assert.ok(oldTurnKey, 'pending turn key must be stored before POST settles');
      await page.getByRole('button', { name: 'New simulation' }).click();
      const afterNewWithPendingTurn = await readRecoveryRecord(
        page,
        me.user.id,
        DEMO_ESTABLISHMENT_ID
      );
      assert.equal(
        afterNewWithPendingTurn.pendingTurnKeys[oldSimulationId],
        oldTurnKey,
        'explicit New simulation must retain unresolved old turn identity'
      );
      assert.ok(
        afterNewWithPendingTurn.retiredSimulationIds[DEMO_AGENT_ID]?.includes(oldSimulationId),
        'explicit New simulation must retire the old simulation identity'
      );
      await setControl(backendBaseUrl, controlToken, { hold_turn: false });
      await new Promise((resolveSettle) => setTimeout(resolveSettle, 250));
      assert.doesNotMatch(
        await getBodyText(page),
        /Retained unresolved old turn identity/,
        'old turn completion must not render after explicit New simulation'
      );
      assert.equal(
        (await readRecoveryRecord(page, me.user.id, DEMO_ESTABLISHMENT_ID))
          .pendingTurnKeys[oldSimulationId],
        oldTurnKey,
        'old pending turn identity must remain retained after stale completion'
      );

      await setControl(backendBaseUrl, controlToken, { fail_turn: true });
      await sendTextTurn(page, 'Uncertain turn body');
      expectedCreateDispatches += 1;
      expectedTurnDispatches += 1;
      await waitForBodyText(page, 'engine_dispatch_uncertain');
      const bodyAfterUncertain = await getBodyText(page);
      assert.match(bodyAfterUncertain, /Customer\s+Uncertain turn body/);
      assert.doesNotMatch(
        bodyAfterUncertain,
        /Agent\s+Simulated agent response to: Uncertain turn body/,
        'uncertain turn must not render an assistant success bubble'
      );
      assert.equal(
        await page.getByRole('button', { name: /Send text turn|Sending/i }).isDisabled(),
        true,
        'terminal uncertain state must disable text submit'
      );
      assert.equal(
        await page.getByRole('button', { name: /Request browser voice ticket|Requesting/i }).isDisabled(),
        true,
        'terminal uncertain state must disable voice-ticket submit'
      );
      await waitForControlState(
        backendBaseUrl,
        controlToken,
        (state) =>
          state.create_dispatches === expectedCreateDispatches
          && state.turn_dispatches === expectedTurnDispatches
      );

      await page.reload({ waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, 'Uncertain turn body');
      assert.equal(pageErrors.length, 0, `page errors: ${pageErrors.join('\n')}`);
      assert.deepEqual(
        badConsole.filter((message) =>
          !message.includes('net::ERR_FAILED')
          && !message.includes('net::ERR_NETWORK_CHANGED')
          && !message.includes('404 (Not Found)')
        ),
        [],
        `unexpected console errors: ${badConsole.join('\n')}`
      );
    } finally {
      if (browser) await browser.close().catch(() => {});
      if (frontendServer) await frontendServer.close().catch(() => {});
      if (backendProcess) await stopProcess(backendProcess);
      restoreEnv('VITE_API_BASE_URL', previousViteApiBaseUrl);
      restoreEnv('VITE_ENABLE_MOCK_DATA', previousViteMockData);
      await rm(fixtureDir, { recursive: true, force: true });
      await releaseBrowserLock();
    }
  }
);

function makeBackendEnv({ databaseUrl, frontendBaseUrl, fixtureDir, controlToken }) {
  return {
    ...process.env,
    PYTHONPATH: 'src',
    APP_ENV: 'development',
    DEBUG: 'false',
    DATABASE_URL: databaseUrl,
    JWT_SECRET_KEY: 'simulation-browser-jwt-secret-with-more-than-32-characters',
    SECRET_KEY: 'simulation-browser-app-secret-with-more-than-32-characters',
    CALL_ENGINE_SERVICE_BEARER_TOKEN: 'simulation-browser-call-engine-token',
    RUNTIME_SERVICE_BEARER_TOKEN: 'simulation-browser-runtime-token',
    TOOL_GATEWAY_SERVICE_TOKEN: 'simulation-browser-tool-gateway-token',
    CALL_ENGINE_MODE: 'fake',
    POST_CALL_MODE: 'disabled',
    CORS_ORIGINS: frontendBaseUrl,
    CAMPAIGN_DIALER_ENABLED: 'false',
    CAMPAIGN_LIVE_APPROVED: 'false',
    AGENT_SIMULATION_LIVE_PROVIDER_ENABLED: 'false',
    CRM_TOOLS_READ_ENABLED: 'false',
    CRM_TOOLS_WRITE_ENABLED: 'false',
    OPERATOR_HANDOFF_ENABLED: 'false',
    WHATSAPP_PERMISSION_REQUESTS_ENABLED: 'false',
    LEGACY_TWILIO_WEBHOOKS_ENABLED: 'false',
    TWILIO_SIGNATURE_BYPASS: 'false',
    TWILIO_VALIDATE_SIGNATURE: 'true',
    TWILIO_ACCOUNT_SID: '',
    TWILIO_AUTH_TOKEN: '',
    TWILIO_PHONE_NUMBER: '',
    SUPABASE_URL: '',
    SUPABASE_KEY: '',
    SUPABASE_SERVICE_ROLE_KEY: '',
    SERVICE_ROLE_KEY: '',
    SUPABASE_JWT_SECRET: '',
    LIVEKIT_API_KEY: '',
    LIVEKIT_API_SECRET: '',
    LIVEKIT_URL: '',
    OPENAI_API_KEY: '',
    REDIS_URL: '',
    SIMULATION_BROWSER_FIXTURE: '1',
    SIMULATION_BROWSER_FIXTURE_DIR: fixtureDir,
    SIMULATION_BROWSER_CONTROL_TOKEN: controlToken,
  };
}

function restoreEnv(name, previousValue) {
  if (previousValue === undefined) {
    delete process.env[name];
  } else {
    process.env[name] = previousValue;
  }
}

async function runBackendCommand(args, env) {
  try {
    return await execFileAsync(backendPython, args, {
      cwd: backendDir,
      env,
      timeout: 60_000,
      maxBuffer: 10 * 1024 * 1024,
    });
  } catch (error) {
    throw new Error(
      `backend command failed: ${backendPython} ${args.join(' ')}\nstdout:\n${error.stdout ?? ''}\nstderr:\n${error.stderr ?? ''}`,
      { cause: error }
    );
  }
}

async function getFreePort() {
  const server = net.createServer();
  await new Promise((resolveListen, rejectListen) => {
    server.once('error', rejectListen);
    server.listen(0, '127.0.0.1', resolveListen);
  });
  const address = server.address();
  const port = typeof address === 'object' && address ? address.port : undefined;
  await new Promise((resolveClose, rejectClose) => {
    server.close((error) => (error ? rejectClose(error) : resolveClose()));
  });
  assert.ok(port, 'failed to allocate a free local port');
  return port;
}

async function waitForBackend(url, backendLogs) {
  const started = Date.now();
  let lastError;
  while (Date.now() - started < 20_000) {
    try {
      const response = await fetch(url);
      if (response.ok) {
        const body = await response.json();
        if (body.status === 'ready') return;
      }
    } catch (error) {
      lastError = error;
    }
    await new Promise((resolvePoll) => setTimeout(resolvePoll, 250));
  }
  throw new Error(
    `backend did not become ready at ${url}: ${lastError?.message ?? 'not ready'}\nstdout:\n${backendLogs.stdout}\nstderr:\n${backendLogs.stderr}`
  );
}

async function loginAndReturnToken(apiBaseUrl, email) {
  const loginResponse = await fetch(`${apiBaseUrl}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password: DEMO_PASSWORD }),
  });
  const loginBody = await loginResponse.text();
  assert.equal(loginResponse.status, 200, `${email} login failed: ${loginBody}`);
  return JSON.parse(loginBody).access_token;
}

function makeApiClient(apiBaseUrl, token) {
  return async function api(path, options = {}) {
    const response = await fetch(`${apiBaseUrl}${path}`, {
      ...options,
      headers: {
        Authorization: `Bearer ${token}`,
        ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
        ...options.headers,
      },
    });
    const text = await response.text();
    if (!response.ok) {
      throw new Error(`API ${path} failed with HTTP ${response.status}: ${text}`);
    }
    return text ? JSON.parse(text) : undefined;
  };
}

async function setControl(backendBaseUrl, token, controls) {
  const response = await fetch(`${backendBaseUrl}/__simulation_test/control`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Simulation-Test-Control': token,
    },
    body: JSON.stringify({
      hold_create: false,
      hold_turn: false,
      fail_turn: false,
      ...controls,
    }),
  });
  assert.equal(response.status, 200, await response.text());
}

async function getControlState(backendBaseUrl, token) {
  const response = await fetch(`${backendBaseUrl}/__simulation_test/state`, {
    headers: { 'X-Simulation-Test-Control': token },
  });
  const text = await response.text();
  assert.equal(response.status, 200, text);
  return JSON.parse(text);
}

async function waitForControlState(backendBaseUrl, token, predicate) {
  const started = Date.now();
  let latest;
  while (Date.now() - started < 15_000) {
    latest = await getControlState(backendBaseUrl, token);
    if (predicate(latest)) return latest;
    await new Promise((resolvePoll) => setTimeout(resolvePoll, 250));
  }
  throw new Error(`control state did not match predicate: ${JSON.stringify(latest)}`);
}

async function writeRecoveryRecord(page, { principalId, establishmentId, record }) {
  await page.evaluate(
    async ({ userId, tenantId, payload }) => {
      const material = new TextEncoder().encode(`${userId}:${tenantId}`);
      const digest = await crypto.subtle.digest('SHA-256', material);
      const scope = `opencall.simulationRecovery.${Array.from(new Uint8Array(digest), (byte) =>
        byte.toString(16).padStart(2, '0')
      ).join('')}`;
      sessionStorage.setItem(scope, JSON.stringify(payload));
    },
    { userId: principalId, tenantId: establishmentId, payload: record }
  );
}

async function readRecoveryRecord(page, principalId, establishmentId) {
  return page.evaluate(
    async ({ userId, tenantId }) => {
      const material = new TextEncoder().encode(`${userId}:${tenantId}`);
      const digest = await crypto.subtle.digest('SHA-256', material);
      const scope = `opencall.simulationRecovery.${Array.from(new Uint8Array(digest), (byte) =>
        byte.toString(16).padStart(2, '0')
      ).join('')}`;
      return JSON.parse(sessionStorage.getItem(scope) || '{}');
    },
    { userId: principalId, tenantId: establishmentId }
  );
}

async function readRecoveryStorage(page) {
  return page.evaluate(() => {
    const entries = {};
    for (let index = 0; index < sessionStorage.length; index += 1) {
      const key = sessionStorage.key(index);
      if (key?.startsWith('opencall.simulationRecovery.')) {
        entries[key] = sessionStorage.getItem(key);
      }
    }
    return entries;
  });
}

async function sendTextTurn(page, text) {
  await page.getByPlaceholder('Type a customer message').fill(text);
  await page.waitForFunction(() => {
    const buttons = [...document.querySelectorAll('button')];
    return buttons.some((button) =>
      /Send text turn/i.test(button.textContent || '') && !button.disabled
    );
  });
  await page.getByRole('button', { name: /Send text turn/i }).click();
  await waitForBodyText(page, text);
}

async function spaNavigate(page, pathname) {
  await page.evaluate((nextPath) => {
    window.history.pushState({}, '', nextPath);
    window.dispatchEvent(new PopStateEvent('popstate'));
  }, pathname);
  await waitForPath(page, pathname);
}

async function waitForBodyText(page, text, timeout = 15_000) {
  try {
    await page.waitForFunction(
      (expected) => document.body?.innerText?.includes(expected),
      text,
      { timeout }
    );
  } catch (error) {
    throw new Error(
      `timed out waiting for body text ${JSON.stringify(text)} at ${page.url()}\nbody:\n${await getBodyText(page)}`,
      { cause: error }
    );
  }
}

async function waitForPath(page, pathname, timeout = 15_000) {
  await page.waitForFunction(
    (expectedPath) => window.location.pathname === expectedPath,
    pathname,
    { timeout }
  );
}

async function getBodyText(page) {
  return page.evaluate(() => document.body?.innerText ?? '');
}

async function stopProcess(child) {
  if (child.exitCode !== null || child.signalCode) return;
  child.kill('SIGTERM');
  await new Promise((resolveStop) => {
    const timer = setTimeout(() => {
      if (child.exitCode === null && !child.signalCode) child.kill('SIGKILL');
      resolveStop();
    }, 5_000);
    child.once('exit', () => {
      clearTimeout(timer);
      resolveStop();
    });
  });
}
