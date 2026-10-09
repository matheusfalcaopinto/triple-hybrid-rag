import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { text as readStreamText } from 'node:stream/consumers';
import { promisify } from 'node:util';
import net from 'node:net';
import test from 'node:test';
import { build as viteBuild, preview as vitePreview } from 'vite';
import { acquireBrowserTestLock, launchChromium } from './browser-runtime.mjs';
import { waitForInitialSseReconciliation, waitForPendingApiRequests } from './browser-request-gates.mjs';

const execFileAsync = promisify(execFile);

const SMOKE_LOGIN = 'admin@demo.opencall.example.com';
const OPERATOR_LOGIN = 'operador@demo.opencall.example.com';
const DEMO_PASSWORD = 'DemoVoiceAgent#2026';
const DEMO_ESTABLISHMENT_ID = 'demo_est_aurora';
const DEMO_AGENT_ID = 'demo_agent_lia';
const DEMO_AGENT_VERSION_ID = 'demo_agent_lia_v1';
const DEMO_CAMPAIGN_ID = 'demo_campaign_solar';
const DEMO_CALL_ID = 'demo_call_twilio_01';
const TENANT_B_PREFIX = 'Browser Tenant B';
const IMPORTED_LEAD_NAME = 'Browser Import Lead, with "quoted" qualifier';
const IMPORTED_LEAD_PHONE = '+5511999999999';
const IMPORTED_LEAD_NOTES = 'Imported via browser smoke, preserves comma\nand multiline notes with "double quotes"';
const API_KEY_SMOKE_NAME = 'Browser smoke lifecycle key';
const AGENT_PUBLICATION_SMOKE_NAME = 'Browser publication smoke agent';

const repoRoot = resolve(new URL('../../..', import.meta.url).pathname);
const frontendDir = resolve(new URL('..', import.meta.url).pathname);
const backendDir = join(repoRoot, 'backend');
const backendPython = process.env.BACKEND_PYTHON || join(backendDir, '.venv/bin/python');
const artifactDir = process.env.PRODUCT_SMOKE_ARTIFACT_DIR;
const layoutMeasurements = [];
const diagnosticStartedAt = Date.now();
const dashboardReloadDiagnosticPath = join(
  process.env.TMPDIR || tmpdir(),
  `product-dashboard-reload-diagnostic-${process.pid}.json`
);

function diagnosticNowMs() {
  return Date.now() - diagnosticStartedAt;
}

function sanitizePath(rawUrl) {
  return new URL(rawUrl).pathname;
}

function sanitizeDiagnosticLocation(location) {
  if (!location?.url) return location;
  try {
    return {
      ...location,
      url: sanitizePath(location.url),
    };
  } catch {
    return {
      ...location,
      url: redactDiagnosticText(location.url),
    };
  }
}

function redactDiagnosticText(text) {
  return String(text)
    .replace(/https?:\/\/[^\s)"'<>]+/g, (rawUrl) => {
      try {
        const url = new URL(rawUrl);
        return `${url.pathname}${url.search ? '?<redacted>' : ''}`;
      } catch {
        return rawUrl;
      }
    })
    .replace(/\b(access_token|token|ticket)=([^&\s"'<>]+)/gi, '$1=<redacted>')
    .replace(/\bBearer\s+[A-Za-z0-9._~+/=-]+/gi, 'Bearer <redacted>')
    .replace(/\bocp_[A-Za-z0-9._-]+/g, 'ocp_<redacted>')
    .replace(/\b(Authorization|X-API-Key|Api-Key)\s*:\s*([^\n\r,}]+)/gi, '$1: <redacted>')
    .replace(/\b(authorization|x-api-key|api-key)=([^&\s"'<>]+)/gi, '$1=<redacted>')
    .replace(/"((?:access_)?token|ticket|authorization|x-api-key|api-key|key)"\s*:\s*"[^"]*"/gi, '"$1":"<redacted>"');
}

function redactBackendAccessLogs(text) {
  return text
    .split('\n')
    .filter((line) => line.includes('/api/v1/') || line.includes('SSE') || line.includes('ERROR') || line.includes('WARNING'))
    .map((line) => redactDiagnosticText(line).replace(/\?.*(?= HTTP\/)/, '?<redacted>'))
    .slice(-160);
}

test('pending API timeout identifies request paths without query credentials', async () => {
  const pending = new Set([{
    method: () => 'POST',
    url: () => 'http://127.0.0.1/api/v1/events/tickets?token=private-ticket#private-fragment',
    resourceType: () => 'fetch',
  }]);
  await assert.rejects(waitForPendingApiRequests(pending, 0), (error) => {
    assert.match(error.message, /1 page API request\(s\)/);
    assert.match(error.message, /POST/);
    assert.match(error.message, /\/api\/v1\/events\/tickets/);
    assert.match(error.message, /fetch/);
    assert.doesNotMatch(error.message, /private-|token=/);
    return true;
  });
  assert.equal(pending.size, 1, 'diagnostics must not discard unsettled requests');
});

test('browser diagnostics redact URL and body credentials before serialization', async () => {
  const page = new EventEmitter();
  page.url = () => 'http://frontend.local/dashboard?access_token=page-secret';
  const buckets = {
    pendingApiRequests: new Set(),
    pendingApiRequestContexts: new Map(),
    requestTimeline: [],
    consoleErrors: [],
    pageErrors: [],
    failedRequests: [],
    badResponses: [],
    sseMonitor: createSseMonitor(),
  };
  buckets.sseMonitor.activePhase = {
    label: 'diagnostic redaction',
    ticketRequestsBefore: 0,
    streamRequestsBefore: 0,
    ticketAborts: [],
    streamAborts: [],
    consoleErrors: [],
  };
  attachBrowserDiagnostics(page, buckets);

  const ticketRequest = fakeRequest(
    'POST',
    'http://127.0.0.1:8000/api/v1/events/tickets?ticket=ticket-secret&access_token=access-secret',
    'fetch',
    'net::ERR_ABORTED'
  );
  const streamRequest = fakeRequest(
    'GET',
    'http://127.0.0.1:8000/api/v1/events/stream?ticket=stream-secret&token=token-secret',
    'eventsource',
    'net::ERR_ABORTED'
  );
  const failedRequest = fakeRequest(
    'GET',
    'http://127.0.0.1:8000/api/v1/calls?access_token=failed-secret',
    'fetch',
    'net::ERR_FAILED'
  );
  const badRequest = fakeRequest(
    'POST',
    'http://127.0.0.1:8000/api/v1/events/tickets?ticket=bad-secret',
    'fetch'
  );
  const badResponse = fakeResponse(
    badRequest,
    'http://127.0.0.1:8000/api/v1/events/tickets?ticket=bad-secret&token=bad-token',
    503,
    'Service Unavailable',
    '{"ticket":"body-ticket-secret","access_token":"body-access-secret","token":"body-token-secret"}'
  );

  page.emit('request', ticketRequest);
  page.emit('requestfailed', ticketRequest);
  page.emit('request', streamRequest);
  page.emit('requestfailed', streamRequest);
  page.emit('request', failedRequest);
  page.emit('requestfailed', failedRequest);
  page.emit('request', badRequest);
  page.emit('response', badResponse);
  page.emit('console', fakeConsoleMessage(
    'error',
    '[SSE] Failed to connect: http://127.0.0.1:8000/api/v1/events/stream?ticket=console-secret Authorization: Bearer bearer-console-secret',
    'http://frontend.local/src/api/hooks/useSSE.ts?token=location-secret'
  ));
  page.emit('pageerror', new Error('boom token=page-error-secret access_token=page-access-secret ocp_page_secret'));
  await new Promise((resolvePromise) => setImmediate(resolvePromise));

  const serialized = JSON.stringify({
    activePhase: buckets.sseMonitor.activePhase,
    navigationPhases: buckets.sseMonitor.navigationPhases,
    unexpectedErrors: buckets.sseMonitor.unexpectedErrors,
    consoleErrors: buckets.consoleErrors,
    pageErrors: buckets.pageErrors,
    failedRequests: buckets.failedRequests,
    badResponses: buckets.badResponses,
    requestTimeline: buckets.requestTimeline,
  });
  assert.match(serialized, /\/api\/v1\/events\/tickets/);
  assert.match(serialized, /\/api\/v1\/events\/stream/);
  assert.doesNotMatch(serialized, /ticket-secret|access-secret|stream-secret|token-secret|failed-secret|bad-secret|bad-token|body-ticket-secret|body-access-secret|body-token-secret|console-secret|bearer-console-secret|location-secret|page-error-secret|page-access-secret|ocp_page_secret/);
  assert.doesNotMatch(serialized, /\?(?:ticket|token|access_token)=/);
});

test('aggregate product defect diagnostics redact displayed API key secrets', async () => {
  const page = {
    url: () => 'http://frontend.local/settings/api-keys?access_token=url-secret',
    evaluate: async () =>
      'API Key Created\nocp_visible_secret_123\nAuthorization: Bearer body-bearer-secret\n{"key":"json-key-secret","access_token":"json-access-secret"}',
  };
  const error = new Error(
    'failed with ocp_error_secret and Bearer error-bearer-secret at http://127.0.0.1:8000/api/v1/api-keys?token=error-url-secret'
  );
  const defect = await makeProductDefect({
    route: '/settings/api-keys',
    expectedText: ['API Key Created'],
    page,
    error,
  });

  assert.equal(defect.currentPath, '/settings/api-keys');
  assert.deepEqual(defect.expectedText, ['API Key Created']);
  const serialized = JSON.stringify(defect);
  assert.match(serialized, /API Key Created/);
  assert.match(serialized, /ocp_<redacted>/);
  assert.match(serialized, /Bearer <redacted>/);
  assert.doesNotMatch(serialized, /ocp_visible_secret_123|body-bearer-secret|json-key-secret|json-access-secret|ocp_error_secret|error-bearer-secret|error-url-secret|url-secret/);
});

function fakeRequest(method, url, resourceType, failureText = null) {
  return {
    method: () => method,
    url: () => url,
    resourceType: () => resourceType,
    failure: () => (failureText ? { errorText: failureText } : null),
  };
}

function fakeResponse(request, url, status, statusText, body) {
  return {
    request: () => request,
    url: () => url,
    status: () => status,
    statusText: () => statusText,
    text: async () => body,
  };
}

function fakeConsoleMessage(type, text, url) {
  return {
    type: () => type,
    text: () => text,
    location: () => ({ url, lineNumber: 1, columnNumber: 1 }),
  };
}

test('full app browser smoke uses real isolated backend APIs and demo fixture data', async (t) => {
  const tmpDir = await mkdtemp(join(tmpdir(), 'opencall-product-smoke-'));
  const databasePath = join(tmpDir, 'control-plane-smoke.db');
  const databaseUrl = `sqlite+aiosqlite:///${databasePath}`;
  const backendPort = await getFreePort();
  const frontendPort = await getFreePort();
  const backendBaseUrl = `http://127.0.0.1:${backendPort}`;
  const frontendBaseUrl = `http://127.0.0.1:${frontendPort}`;
  const backendApiBaseUrl = `${backendBaseUrl}/api/v1`;
  const releaseBrowserLock = await acquireBrowserTestLock();

  let backendProcess;
  let frontendServer;
  let browser;
  let page;
  const previousViteApiBaseUrl = process.env.VITE_API_BASE_URL;
  const previousViteMockData = process.env.VITE_ENABLE_MOCK_DATA;

  const backendLogs = { stdout: '', stderr: '' };
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];
  const badResponses = [];
  const pendingApiRequests = new Set();
  const pendingApiRequestContexts = new Map();
  const requestTimeline = [];
  const sseMonitor = createSseMonitor();
  const productDefects = [];
  const completedChecks = [];

  const backendEnv = makeBackendEnv(databaseUrl, frontendBaseUrl);

  try {
    await runBackendCommand(['-m', 'alembic', 'upgrade', 'head'], backendEnv);
    const seedResult = await runBackendCommand(
      ['-m', 'control_plane.demo.cli', 'seed', '--database-url', databaseUrl],
      backendEnv
    );
    assert.match(seedResult.stdout, /"ready": true/, 'demo seed did not report ready=true');

    backendProcess = spawn(
      backendPython,
      [
        '-m',
        'uvicorn',
        'control_plane.app:app',
        '--host',
        '127.0.0.1',
        '--port',
        String(backendPort),
        '--log-level',
        'info',
        '--access-log',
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
    backendProcess.on('exit', (code, signal) => {
      if (code !== 0 && signal !== 'SIGTERM') {
        backendLogs.stderr += `\nbackend exited code=${code} signal=${signal}\n`;
      }
    });

    await waitForBackend(`${backendBaseUrl}/readyz`, backendLogs);

    await verifyApiLogin(backendApiBaseUrl, SMOKE_LOGIN);
    await verifyApiLogin(backendApiBaseUrl, OPERATOR_LOGIN);
    completedChecks.push('admin and operator can login through real /auth/login and /auth/me');

    const operatorTokenForTenantFixture = await loginAndReturnToken(backendApiBaseUrl, OPERATOR_LOGIN);
    const tenantBFixture = await createTenantSwitchFixture(
      makeApiClient(backendApiBaseUrl, operatorTokenForTenantFixture),
      SMOKE_LOGIN
    );
    completedChecks.push('isolated tenant B fixture created through real operator APIs');

    process.env.VITE_API_BASE_URL = backendBaseUrl;
    process.env.VITE_ENABLE_MOCK_DATA = 'false';

    const frontendOutDir = join(tmpDir, 'frontend-dist');
    const frontendViteConfig = {
      root: frontendDir,
      configFile: join(frontendDir, 'vite.config.ts'),
      cacheDir: join(tmpDir, '.vite-product-cache'),
      logLevel: 'error',
      mode: 'test',
      envFile: false,
      define: {
        'import.meta.env.VITE_API_BASE_URL': JSON.stringify(backendBaseUrl),
        'import.meta.env.VITE_ENABLE_MOCK_DATA': JSON.stringify('false'),
      },
      build: {
        outDir: frontendOutDir,
        emptyOutDir: true,
      },
    };
    const buildResult = await viteBuild(frontendViteConfig);
    const bundle = inspectInitialBundle(buildResult);
    t.diagnostic(`Production JS: ${JSON.stringify(bundle)}`);
    try {
      assert.ok(bundle.initialBytes < 500_000, `initial static JS is ${bundle.initialBytes} bytes (budget 500000)`);
      assert.deepEqual(bundle.eagerOperationalModules, [], 'operational pages must not be in the initial static graph');
    } catch (error) {
      productDefects.push(await makeProductDefect({
        route: '<production bundle>',
        error,
        includeBody: false,
      }));
    }
    frontendServer = await vitePreview({
      ...frontendViteConfig,
      preview: {
        host: '127.0.0.1',
        port: frontendPort,
        strictPort: true,
      },
    });

    browser = await launchChromium();
    t.diagnostic(`Chromium version: ${browser.version()}`);
    page = await browser.newPage();
    const scriptRequests = new Set();
    page.on('request', (request) => {
      if (request.resourceType() === 'script') scriptRequests.add(new URL(request.url()).pathname);
    });
    await installLocalOnlyAssetRoutes(page);
    attachBrowserDiagnostics(page, {
      frontendBaseUrl,
      consoleErrors,
      pageErrors,
      failedRequests,
      badResponses,
      pendingApiRequests,
      pendingApiRequestContexts,
      requestTimeline,
      sseMonitor,
    });

    await page.goto(`${frontendBaseUrl}/login`, { waitUntil: 'domcontentloaded' });
    await page.locator('input[type="email"]').waitFor({ state: 'visible' });
    try {
      assert.ok(scriptRequests.size > 0, 'login must load the production entry');
      assert.deepEqual(
        [...scriptRequests].filter((path) => !bundle.initialFiles.some((file) => path.endsWith(`/${file}`))),
        [],
        'login eagerly requested deferred operational JavaScript'
      );
    } catch (error) {
      productDefects.push(await makeProductDefect({
        route: '/login JS loading',
        error,
        includeBody: false,
      }));
    }
    await page.locator('input[type="email"]').fill(SMOKE_LOGIN);
    await page.locator('input[type="password"]').fill(DEMO_PASSWORD);
    await page.getByRole('button', { name: /sign in/i }).click();
    try {
      await waitForPath(page, '/dashboard');
    } catch (error) {
      throw new Error(
        `login did not reach /dashboard\ncurrentPath: ${sanitizePath(page.url())}\nbody:\n${await getDiagnosticBodyText(page)}\nconsoleErrors:\n${JSON.stringify(consoleErrors, null, 2)}\nbadResponses:\n${JSON.stringify(badResponses, null, 2)}`,
        { cause: error }
      );
    }
    await waitForBodyText(page, 'Aurora Energia Solar');
    // The shell renders before the lazy dashboard module and its requests.
    // Reload only after the destination content has actually mounted.
    await waitForBodyText(page, 'Recent calls');
    await waitForPendingApiRequests(pendingApiRequests);
    completedChecks.push('login reaches dashboard with selected demo establishment');

    const accessToken = await page.evaluate(() => localStorage.getItem('access_token'));
    assert.ok(accessToken, 'login did not persist access_token');
    const api = makeApiClient(backendApiBaseUrl, accessToken);
    const apiRaw = makeRawApiClient(backendApiBaseUrl, accessToken);

    const me = await api('/auth/me');
    assert.equal(me.user.default_establishment_id, DEMO_ESTABLISHMENT_ID);
    assert.ok(
      me.memberships?.some((membership) => membership.establishment_name === 'Aurora Energia Solar'),
      'auth/me did not return the demo establishment'
    );
    completedChecks.push('/auth/me returns demo tenant');

    try {
      await runExpectedSseNavigationPhase(
        sseMonitor,
        'dashboard reload after auth/me',
        async () => {
          await waitForInitialSseReconciliation(sseMonitor, pendingApiRequests);
          await page.reload({ waitUntil: 'domcontentloaded' });
          await waitForBodyText(page, 'Aurora Energia Solar');
          await waitForBodyText(page, 'Recent calls');
          await waitForPendingApiRequests(pendingApiRequests);
        }
      );
      await writeDashboardReloadDiagnostic({
        reproduced: false,
        errorMessage: null,
        page,
        pendingApiRequests,
        pendingApiRequestContexts,
        requestTimeline,
        sseMonitor,
        backendLogs,
      });
    } catch (error) {
      await writeDashboardReloadDiagnostic({
        reproduced: true,
        errorMessage: error.message,
        page,
        pendingApiRequests,
        pendingApiRequestContexts,
        requestTimeline,
        sseMonitor,
        backendLogs,
      });
      throw new Error(
        [
          error.message,
          `dashboard reload diagnostic: ${dashboardReloadDiagnosticPath}`,
        ].join('\n'),
        { cause: error }
      );
    }
    assert.match(page.url(), /\/dashboard$/);
    completedChecks.push('/auth/me-backed reload preserves session');

    const fixture = await readFixtureData(api);

    await checkTenantSwitchingRegression(
      productDefects,
      completedChecks,
      page,
      api,
      apiRaw,
      sseMonitor,
      frontendBaseUrl,
      tenantBFixture
    );

    await checkMembershipAdministration(productDefects, completedChecks, page, api,
      backendApiBaseUrl, frontendBaseUrl, tenantBFixture);

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/dashboard`, [
      'Aurora Energia Solar',
      'Recent calls',
      fixture.firstCall.from_e164,
    ]);
    await assertSseSteadyState(page, sseMonitor);
    completedChecks.push('dashboard SSE steady-state has no ticket or stream churn while idle');
    await checkDashboardActivity(productDefects, completedChecks, page, api, apiRaw);

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/leads`, [
      'Marina Costa',
      'Carla Nunes',
      'demo_smoketest',
    ]);

    await checkLeadImport(productDefects, completedChecks, page, api, frontendBaseUrl);

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/agents`, [
      'Lia - Qualificacao Solar',
      'Active',
    ]);
    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/agents/${DEMO_AGENT_ID}/config`, [
      'Agent configuration',
      'Published version demo-v1 is active',
      `Active version id: ${DEMO_AGENT_VERSION_ID}`,
    ]);
    await checkAgentPublicationWorkflow(
      productDefects,
      completedChecks,
      page,
      browser,
      api,
      apiRaw,
      backendApiBaseUrl,
      badResponses,
      consoleErrors,
      sseMonitor,
      frontendBaseUrl
    );

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/calls/history`, [
      fixture.firstCall.from_e164,
      'completed',
    ]);
    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/calls/${DEMO_CALL_ID}`, [
      'Call Details',
      'Oi, aqui e a Lia da Aurora Energia',
      'Pode sim. Eu sou Marina Costa',
    ]);

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/campaigns`, [
      'Demo Solar - Leads Controlados',
      'paused',
      '12',
    ]);
    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/campaigns/${DEMO_CAMPAIGN_ID}`, [
      'Demo Solar - Leads Controlados',
      'Provider',
      'fake',
      '1/min',
    ]);

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/handoffs`, [
      'Cliente quer falar com humano antes de agendar vistoria.',
      'Lead pediu especialista para proposta final.',
    ]);

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/settings/integrations`, [
      'CRM Demo Controlado',
      'CRM Aurora Demo',
    ]);
    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/settings/api-keys`, [
      'Demo disabled API key placeholder',
      'ocp_demo_dis',
    ]);
    await checkApiKeyLifecycle(
      productDefects,
      completedChecks,
      page,
      api,
      apiRaw,
      sseMonitor,
      frontendBaseUrl
    );

    await checkRoute(productDefects, completedChecks, page, sseMonitor, `${frontendBaseUrl}/reports/analytics`, [
      'Total calls',
      'fake8',
      'twilio8',
      'claimed1',
      'Handoffs',
    ]);
    await checkReportHeadlineTotals(productDefects, completedChecks, page, api);
    await checkReportCsvDownload(productDefects, completedChecks, page, apiRaw, sseMonitor, frontendBaseUrl);

    await checkLeadPaginationAndFreshSelection(
      productDefects,
      completedChecks,
      page,
      sseMonitor,
      api,
      frontendBaseUrl
    );

    if (artifactDir) {
      await mkdir(artifactDir, { recursive: true });
      await writeFile(join(artifactDir, 'measurements.json'), JSON.stringify({ bundle, layoutMeasurements }, null, 2));
    }

    assertSseNavigationPhases(sseMonitor);

    assert.deepEqual(
      {
        sseErrors: sseMonitor.unexpectedErrors,
        consoleErrors,
        pageErrors,
        failedRequests,
        badResponses,
        productDefects,
      },
      {
        sseErrors: [],
        consoleErrors: [],
        pageErrors: [],
        failedRequests: [],
        badResponses: [],
        productDefects: [],
      },
      `browser smoke found product/runtime failures after checks: ${completedChecks.join(', ')}`
    );
  } finally {
    if (page) await page.close().catch(() => {});
    if (browser) await browser.close().catch(() => {});
    if (frontendServer) await closeFrontendServer(frontendServer);
    if (backendProcess) await stopProcess(backendProcess);
    await rm(tmpDir, { recursive: true, force: true });
    restoreEnv('VITE_API_BASE_URL', previousViteApiBaseUrl);
    restoreEnv('VITE_ENABLE_MOCK_DATA', previousViteMockData);
    await releaseBrowserLock();
  }
});

function makeBackendEnv(databaseUrl, frontendBaseUrl) {
  return {
    ...process.env,
    PYTHONPATH: 'src',
    APP_ENV: 'development',
    DEBUG: 'false',
    DATABASE_URL: databaseUrl,
    JWT_SECRET_KEY: 'product-smoke-jwt-secret-with-more-than-32-characters',
    SECRET_KEY: 'product-smoke-app-secret-with-more-than-32-characters',
    CALL_ENGINE_SERVICE_BEARER_TOKEN: 'product-smoke-call-engine-token',
    RUNTIME_SERVICE_BEARER_TOKEN: 'product-smoke-runtime-token',
    TOOL_GATEWAY_SERVICE_TOKEN: 'product-smoke-tool-gateway-token',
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
    SUPABASE_SERVICE_ROLE_KEY: '',
    SUPABASE_JWT_SECRET: '',
    LIVEKIT_API_KEY: '',
    LIVEKIT_API_SECRET: '',
    LIVEKIT_URL: '',
    OPENAI_API_KEY: '',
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
  await new Promise((resolvePromise, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolvePromise);
  });
  const address = server.address();
  const port = typeof address === 'object' && address ? address.port : undefined;
  await new Promise((resolvePromise, reject) => server.close((error) => (error ? reject(error) : resolvePromise())));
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
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }
  throw new Error(
    `backend did not become ready at ${url}: ${lastError?.message ?? 'not ready'}\nstdout:\n${backendLogs.stdout}\nstderr:\n${backendLogs.stderr}`
  );
}

function createSseMonitor() {
  return {
    activePhase: null,
    navigationPhases: [],
    ticketRequests: 0,
    streamRequests: 0,
    connections: 0,
    unexpectedErrors: [],
  };
}

function attachBrowserDiagnostics(page, buckets) {
  page.pendingApiRequestsForSmoke = buckets.pendingApiRequests;
  page.sseMonitorForSmoke = buckets.sseMonitor;
  const requestContexts = new WeakMap();
  page.on('request', (request) => {
    const context = {
      atMs: diagnosticNowMs(),
      startedOnPath: new URL(page.url()).pathname,
      phase: buckets.sseMonitor.activePhase?.label ?? null,
      method: request.method(),
      path: sanitizePath(request.url()),
      resourceType: request.resourceType(),
    };
    requestContexts.set(request, context);
    const url = request.url();
    if (url.includes('/api/v1/')) {
      buckets.requestTimeline.push({
        event: 'request',
        ...context,
      });
    }
    if (url.includes('/api/v1/events/tickets')) {
      buckets.sseMonitor.ticketRequests += 1;
    }
    if (url.includes('/api/v1/events/stream')) {
      buckets.sseMonitor.streamRequests += 1;
    }
    if (url.includes('/api/v1/') && !url.includes('/api/v1/events/stream')) {
      buckets.pendingApiRequests.add(request);
      buckets.pendingApiRequestContexts.set(request, context);
    }
  });
  page.on('requestfinished', (request) => {
    buckets.pendingApiRequests.delete(request);
    buckets.pendingApiRequestContexts.delete(request);
    if (request.url().includes('/api/v1/')) {
      const context = requestContexts.get(request);
      buckets.requestTimeline.push({
        event: 'requestfinished',
        atMs: diagnosticNowMs(),
        method: request.method(),
        path: sanitizePath(request.url()),
        resourceType: request.resourceType(),
        startedOnPath: context?.startedOnPath,
        phase: context?.phase,
        ageMs: context?.atMs === undefined ? undefined : diagnosticNowMs() - context.atMs,
      });
    }
  });
  page.on('console', (message) => {
    if (message.type() === 'log' && message.text() === '[SSE] Connected') {
      buckets.sseMonitor.connections += 1;
    }
    if (message.type() !== 'error') return;
    const entry = {
      text: redactDiagnosticText(message.text()),
      location: sanitizeDiagnosticLocation(message.location()),
    };
    if (message.text().startsWith('[SSE] Error:') || message.text().startsWith('[SSE] Failed to connect:')) {
      if (buckets.sseMonitor.activePhase) {
        buckets.sseMonitor.activePhase.consoleErrors.push(entry);
      } else {
        buckets.sseMonitor.unexpectedErrors.push(entry);
      }
      return;
    }
    buckets.consoleErrors.push(entry);
  });
  page.on('pageerror', (error) => {
    buckets.pageErrors.push(redactDiagnosticText(error.message));
  });
  page.on('requestfailed', (request) => {
    buckets.pendingApiRequests.delete(request);
    buckets.pendingApiRequestContexts.delete(request);
    const url = request.url();
    const context = requestContexts.get(request);
    if (url.includes('/api/v1/')) {
      buckets.requestTimeline.push({
        event: 'requestfailed',
        atMs: diagnosticNowMs(),
        method: request.method(),
        path: sanitizePath(url),
        resourceType: request.resourceType(),
        startedOnPath: context?.startedOnPath,
        phase: context?.phase,
        ageMs: context?.atMs === undefined ? undefined : diagnosticNowMs() - context.atMs,
        failure: request.failure()?.errorText,
      });
    }
    if (url.includes('/api/v1/events/tickets') && request.failure()?.errorText === 'net::ERR_ABORTED') {
      const entry = {
        method: request.method(),
        path: sanitizePath(url),
        failure: request.failure()?.errorText,
      };
      if (buckets.sseMonitor.activePhase) {
        buckets.sseMonitor.activePhase.ticketAborts.push(entry);
      } else {
        buckets.sseMonitor.unexpectedErrors.push(entry);
      }
      return;
    }
    if (url.includes('/api/v1/events/stream') && request.failure()?.errorText === 'net::ERR_ABORTED') {
      const entry = {
        method: request.method(),
        path: sanitizePath(url),
        failure: request.failure()?.errorText,
      };
      if (buckets.sseMonitor.activePhase) {
        buckets.sseMonitor.activePhase.streamAborts.push(entry);
      } else {
        buckets.sseMonitor.unexpectedErrors.push(entry);
      }
      return;
    }
    buckets.failedRequests.push({
      method: request.method(),
      path: sanitizePath(url),
      failure: request.failure()?.errorText,
      ...requestContexts.get(request),
      failedOnPath: new URL(page.url()).pathname,
    });
  });
  page.on('response', async (response) => {
    const url = response.url();
    if (url.includes('/api/v1/')) {
      const request = response.request();
      const context = requestContexts.get(request);
      buckets.requestTimeline.push({
        event: 'response',
        atMs: diagnosticNowMs(),
        status: response.status(),
        method: request.method(),
        path: sanitizePath(url),
        resourceType: request.resourceType(),
        startedOnPath: context?.startedOnPath,
        phase: context?.phase,
        ageMs: context?.atMs === undefined ? undefined : diagnosticNowMs() - context.atMs,
      });
    }
    if (!url.includes('/api/v1/') || response.status() < 400) return;
    let body = '';
    try {
      body = await response.text();
    } catch {
      body = '<unreadable>';
    }
    buckets.badResponses.push({
      status: response.status(),
      path: sanitizePath(url),
      body: redactDiagnosticText(body).slice(0, 500),
    });
  });
}

async function installLocalOnlyAssetRoutes(page) {
  await page.route('https://images.unsplash.com/**', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'image/svg+xml',
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" />',
    })
  );
  await page.route('https://fonts.googleapis.com/**', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'text/css',
      body: '',
    })
  );
  await page.route('https://fonts.gstatic.com/**', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'font/woff2',
      body: Buffer.from(''),
    })
  );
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

function makeRawApiClient(apiBaseUrl, token) {
  return async function apiRaw(path, options = {}) {
    const { skipBearer = false, ...fetchOptions } = options;
    const headers = new Headers(fetchOptions.headers);
    if (token && !skipBearer && !headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${token}`);
    }
    if (!headers.has('Content-Type') && fetchOptions.body && !(fetchOptions.body instanceof FormData)) {
      headers.set('Content-Type', 'application/json');
    }
    const response = await fetch(`${apiBaseUrl}${path}`, {
      ...fetchOptions,
      headers,
    });
    const bodyText = await response.text();
    let body = bodyText;
    try {
      body = bodyText ? JSON.parse(bodyText) : undefined;
    } catch {
      // Keep non-JSON bodies as text for CSV/error assertions.
    }
    return {
      status: response.status,
      ok: response.ok,
      headers: response.headers,
      text: bodyText,
      body,
    };
  };
}

async function readFixtureData(api) {
  const [leads, agents, versions, calls] = await Promise.all([
    api(`/leads?establishment_id=${DEMO_ESTABLISHMENT_ID}&limit=50`),
    api(`/establishments/${DEMO_ESTABLISHMENT_ID}/agents`),
    api(`/agents/${DEMO_AGENT_ID}/versions`),
    api(`/calls?establishment_id=${DEMO_ESTABLISHMENT_ID}&limit=50`),
  ]);

  assert.ok(leads.items?.some((lead) => lead.name === 'Marina Costa'), 'fixture lead Marina Costa missing');
  assert.ok(agents.items?.some((agent) => agent.id === DEMO_AGENT_ID), 'fixture agent missing');
  assert.ok(versions.some((version) => version.id === DEMO_AGENT_VERSION_ID), 'fixture active version missing');
  assert.ok(calls.items?.some((call) => call.call_id === DEMO_CALL_ID), 'fixture call missing');

  return {
    firstCall: calls.items.find((call) => call.call_id === DEMO_CALL_ID),
  };
}

async function createTenantSwitchFixture(operatorApi, adminEmail) {
  const suffix = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  const establishment = await operatorApi('/establishments', {
    method: 'POST',
    body: JSON.stringify({
      name: `${TENANT_B_PREFIX} ${suffix}`,
      timezone: 'America/Sao_Paulo',
      locale: 'en-US',
    }),
  });
  const membership = await operatorApi(`/establishments/${establishment.id}/users`, {
    method: 'POST',
    body: JSON.stringify({
      email: adminEmail,
      role: 'viewer',
    }),
  });
  assert.equal(membership.status, 'added', 'tenant B fixture did not add the existing demo admin user');
  const lead = await operatorApi(`/leads?establishment_id=${establishment.id}`, {
    method: 'POST',
    body: JSON.stringify({
      phone_e164: `+5511777${Math.floor(100000 + Math.random() * 899999)}`,
      name: `Tenant B Lead ${suffix}`,
      email: `tenant-b-${suffix}@demo.opencall.example.com`,
      source: 'tenant_switch_smoke',
      notes: 'Created by product browser tenant-switch coverage.',
    }),
  });

  return {
    establishmentId: establishment.id,
    establishmentName: establishment.name,
    lead,
  };
}

async function checkTenantSwitchingRegression(
  productDefects,
  completedChecks,
  page,
  api,
  apiRaw,
  sseMonitor,
  frontendBaseUrl,
  tenantBFixture
) {
  try {
    await runExpectedSseNavigationPhase(
      sseMonitor,
      `${new URL(page.url()).pathname || '<initial>'} -> /dashboard tenant switching`,
      async () => {
        await page.goto(`${frontendBaseUrl}/dashboard`, { waitUntil: 'domcontentloaded' });
        await waitForBodyText(page, 'Recent calls');
        await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
      }
    );

    const tenantSelect = page.getByLabel('Active establishment');
    await tenantSelect.waitFor({ state: 'visible' });
    assert.equal(await tenantSelect.evaluate((select) => select.tagName), 'SELECT');

    const options = await tenantSelect.locator('option').evaluateAll((optionsElements) =>
      optionsElements.map((option) => ({
        value: option.value,
        label: option.textContent?.replace(/\s+/g, ' ').trim(),
      }))
    );
    assert.ok(
      options.some((option) => option.value === DEMO_ESTABLISHMENT_ID && option.label.includes('Aurora Energia Solar')),
      `tenant selector missing Aurora option: ${JSON.stringify(options)}`
    );
    assert.ok(
      options.some((option) => option.value === tenantBFixture.establishmentId && option.label.includes(tenantBFixture.establishmentName)),
      `tenant selector missing tenant B option: ${JSON.stringify(options)}`
    );
    await waitForBodyText(page, 'admin');

    const refreshButton = page.getByRole('button', { name: /Refresh access/i });
    const refreshResponsePromise = page.waitForResponse(
      (response) =>
        new URL(response.url()).pathname === '/api/v1/auth/me' &&
        response.request().method() === 'GET' &&
        response.status() === 200,
      { timeout: 10_000 }
    );
    await refreshButton.click();
    const refreshedAccess = await (await refreshResponsePromise).json();
    assert.ok(
      refreshedAccess.memberships?.some(
        (membership) =>
          membership.establishment_id === tenantBFixture.establishmentId &&
          membership.role === 'viewer'
      ),
      'Refresh access did not reload the real tenant B viewer membership from /auth/me'
    );
    await assertTenantOption(page, tenantBFixture.establishmentId, tenantBFixture.establishmentName);

    await assertCreatedMembershipAppearsAfterRefresh(page, api);
    await assertEstablishmentCreateRefreshesMembershipSelector(page, frontendBaseUrl);
    await assertTenantSwitchCancel(page, tenantSelect, tenantBFixture);
    await switchTenantAndAccept(page, tenantBFixture.establishmentId, {
      expectedConfirm: /dashboard|discard|draft|audio|reset/i,
    });
    await waitForPath(page, '/dashboard');
    await waitForBodyText(page, tenantBFixture.establishmentName);
    await assertActiveTenantRole(page, 'viewer');
    await waitForBodyText(page, 'Recent calls');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    await page.getByRole('main').waitFor({ state: 'visible' });
    assert.equal(await page.evaluate(() => document.activeElement === document.querySelector('main')), true);

    await checkResponsiveRoute(page, '/dashboard tenant B');
    await captureTenantBScreenshots(page, 'tenant-b-dashboard');
    await assertTenantBDataAndViewerRole(page, apiRaw, frontendBaseUrl, tenantBFixture);

    await runPageSseNavigationPhase(page, 'tenant B explicit dashboard navigation persistence', async () => {
      await settleBeforeNavigation(page);
      await page.goto(`${frontendBaseUrl}/dashboard`, { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, tenantBFixture.establishmentName);
      await waitForBodyText(page, 'Recent calls');
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
    await runPageSseNavigationPhase(page, 'tenant B reload persistence', async () => {
      await settleBeforeNavigation(page);
      await page.reload({ waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, tenantBFixture.establishmentName);
      await assertActiveTenantRole(page, 'viewer');
      await waitForBodyText(page, 'Recent calls');
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
    assert.equal(await page.getByLabel('Active establishment').inputValue(), tenantBFixture.establishmentId);

    await page.evaluate(() => localStorage.setItem('current_establishment_id', 'unknown_establishment_from_browser_test'));
    await runPageSseNavigationPhase(page, 'unknown stored tenant id reload fallback', async () => {
      await settleBeforeNavigation(page);
      await page.reload({ waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, 'Aurora Energia Solar');
      await waitForBodyText(page, 'Recent calls');
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
    assert.equal(await page.getByLabel('Active establishment').inputValue(), DEMO_ESTABLISHMENT_ID);

    await assertSwitchDiscardsUnsavedRouteState(page, frontendBaseUrl, tenantBFixture);
    await assertTenantOwnedDetailIsRejected(page, frontendBaseUrl, tenantBFixture);
    await assertLateTenantAReadDoesNotRepaintTenantB(page, frontendBaseUrl, tenantBFixture);
    await assertPendingMutationBlocksTenantSwitch(page, frontendBaseUrl, tenantBFixture);

    await ensureTenantSelected(page, DEMO_ESTABLISHMENT_ID);
    await waitForPath(page, '/dashboard');
    await waitForBodyText(page, 'Aurora Energia Solar');
    await assertActiveTenantRole(page, 'admin');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);

    completedChecks.push(
      'tenant selector options, refresh, confirm cancel/accept, persistence fallback, role/data partition, detail rejection, late-read guard, pending mutation guard, focus, keyboard, and viewport coverage'
    );
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/tenant switching',
      expectedText: [
        'Active establishment',
        tenantBFixture.establishmentName,
        tenantBFixture.lead.name,
        'Refresh access',
      ],
      page,
      error,
    }));
  } finally {
    await recoverToDemoTenant(page).catch(() => {});
  }
}

async function checkMembershipAdministration(defects, completed, page, api, backendApiBaseUrl, frontendBaseUrl, tenantB) {
  const originalMembers = await api(`/establishments/${DEMO_ESTABLISHMENT_ID}/users`);
  const operator = originalMembers.find((member) => member.email === OPERATOR_LOGIN);
  assert.ok(operator, 'operator fixture must be a member');
  // Keep the shared operator's default tenant intact for later smoke scenarios.
  const tenant = await api('/establishments', { method: 'POST', body: JSON.stringify({
    name: 'Membership browser tenant', slug: `membership-${Date.now()}`, timezone: 'UTC',
  }) });
  const usersPath = `/establishments/${tenant.id}/users`;
  await api(usersPath, { method: 'POST', body: JSON.stringify({ email: OPERATOR_LOGIN, role: operator.role }) });
  const navigateMembers = async (establishmentId, text) => {
    await runPageSseNavigationPhase(page, `members ${establishmentId}`, async () => {
      await settleBeforeNavigation(page);
      await page.goto(`${frontendBaseUrl}/establishments/${establishmentId}/members`, { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, text);
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
  };
  try {
    await page.getByRole('button', { name: 'Refresh access', exact: true }).click();
    await assertTenantOption(page, tenant.id, tenant.name);
    await ensureTenantSelected(page, tenant.id);
    await navigateMembers(tenant.id, OPERATOR_LOGIN);
    const row = page.getByRole('region', { name: `Member ${OPERATOR_LOGIN}`, exact: true });
    assert.equal(await row.getByLabel(`Role for ${OPERATOR_LOGIN}`, { exact: true }).inputValue(), 'operator');
    await checkResponsiveRoute(page, '/establishments/members admin');
    await captureTenantBScreenshots(page, 'members-admin');

    await row.getByLabel(`Role for ${OPERATOR_LOGIN}`, { exact: true }).selectOption('viewer');
    await row.getByRole('button', { name: 'Save role', exact: true }).click();
    await waitForBodyText(page, `Role updated for ${OPERATOR_LOGIN}.`);
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    assert.equal((await api(usersPath)).find((member) => member.id === operator.id).role, 'viewer');

    page.once('dialog', (dialog) => dialog.accept());
    await row.getByRole('button', { name: 'Remove member', exact: true }).click();
    await waitForBodyText(page, 'Their account was not deleted.');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    assert.ok(!(await api(usersPath)).some((member) => member.id === operator.id));
    const operatorToken = await loginAndReturnToken(backendApiBaseUrl, OPERATOR_LOGIN);
    const operatorMe = await makeApiClient(backendApiBaseUrl, operatorToken)('/auth/me');
    assert.equal(operatorMe.user.default_establishment_id, DEMO_ESTABLISHMENT_ID);
    assert.ok(operatorMe.memberships.some((membership) => membership.establishment_id === DEMO_ESTABLISHMENT_ID && membership.role === 'operator'));
    assert.ok(operatorMe.memberships.some((membership) => membership.establishment_id === tenantB.establishmentId && membership.role === 'admin'));

    await page.getByLabel('Email', { exact: true }).fill(OPERATOR_LOGIN);
    await page.getByLabel('Initial role', { exact: true }).selectOption('operator');
    await page.getByRole('button', { name: 'Add member', exact: true }).click();
    await waitForBodyText(page, `${OPERATOR_LOGIN} added to this establishment.`);
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    assert.equal((await api(usersPath)).find((member) => member.id === operator.id).role, 'operator');

    await page.getByLabel('Email', { exact: true }).fill('pending-browser@example.com');
    await page.getByRole('button', { name: 'Add member', exact: true }).click();
    await waitForBodyText(page, 'No email was sent; invitation acceptance is unavailable.');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    assert.ok(!(await api(usersPath)).some((member) => member.email === 'pending-browser@example.com'));

    await switchTenantAndAccept(page, tenantB.establishmentId);
    await waitForBodyText(page, 'Recent calls');
    await navigateMembers(tenantB.establishmentId, 'Read-only access.');
    assert.equal(await page.getByRole('button', { name: 'Add member', exact: true }).count(), 0);
    assert.equal(await page.getByRole('button', { name: 'Save role', exact: true }).count(), 0);
    await checkResponsiveRoute(page, '/establishments/members viewer');
    await captureTenantBScreenshots(page, 'members-viewer');
    completed.push('membership UI lists persisted roles, saves/removes/re-adds an account with other tenant preserved, distinguishes undelivered invitation and enforces viewer UI');
  } catch (error) {
    defects.push(await makeProductDefect({
      route: '/establishments/:id/members',
      page,
      error,
    }));
  } finally {
    const members = await api(usersPath);
    if (!members.some((member) => member.id === operator.id)) {
      await api(usersPath, { method: 'POST', body: JSON.stringify({ email: OPERATOR_LOGIN, role: operator.role }) });
    } else if (members.find((member) => member.id === operator.id).role !== operator.role) {
      await api(`${usersPath}/${operator.id}`, { method: 'PATCH', body: JSON.stringify({ role: operator.role }) });
    }
    await recoverToDemoTenant(page);
  }
}

async function assertTenantOption(page, establishmentId, establishmentName) {
  const option = page.getByLabel('Active establishment').locator(`option[value="${establishmentId}"]`);
  await option.waitFor({ state: 'attached' });
  assert.match(await option.textContent(), new RegExp(escapeRegExp(establishmentName)));
}

async function assertActiveTenantRole(page, role) {
  const selectedOption = await page.getByLabel('Active establishment').evaluate((select) => {
    const selected = select.selectedOptions?.[0];
    return selected?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
  });
  assert.match(selectedOption, new RegExp(`\\(${escapeRegExp(role)}\\)$`));

  const profileRole = page.locator('.topbar__profile small');
  await profileRole.filter({ hasText: new RegExp(`^${escapeRegExp(role)}$`) }).waitFor({ state: 'visible' });
}

async function recoverToDemoTenant(page) {
  const tenantSelect = page.getByLabel('Active establishment');
  await tenantSelect.waitFor({ state: 'visible', timeout: 5_000 });
  if (await tenantSelect.inputValue() !== DEMO_ESTABLISHMENT_ID) {
    await runPageSseNavigationPhase(page, 'tenant switching recovery to demo dashboard', async () => {
      await settleBeforeNavigation(page);
      await page.evaluate((establishmentId) => {
        localStorage.setItem('current_establishment_id', establishmentId);
      }, DEMO_ESTABLISHMENT_ID);
      await page.goto(new URL('/dashboard', page.url()).toString(), { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, 'Aurora Energia Solar');
      await waitForBodyText(page, 'Recent calls');
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
  } else if (new URL(page.url()).pathname !== '/dashboard') {
    await runPageSseNavigationPhase(page, 'tenant switching recovery navigation to dashboard', async () => {
      await settleBeforeNavigation(page);
      await page.goto(new URL('/dashboard', page.url()).toString(), { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, 'Aurora Energia Solar');
      await waitForBodyText(page, 'Recent calls');
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
  } else {
    await waitForBodyText(page, 'Aurora Energia Solar');
    await waitForBodyText(page, 'Recent calls');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  }
}

async function assertCreatedMembershipAppearsAfterRefresh(page, api) {
  const suffix = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  const establishment = await api('/establishments', {
    method: 'POST',
    body: JSON.stringify({
      name: `Refresh Membership Tenant ${suffix}`,
      timezone: 'America/Sao_Paulo',
      locale: 'en-US',
    }),
  });
  const tenantSelect = page.getByLabel('Active establishment');
  assert.equal(
    await tenantSelect.locator(`option[value="${establishment.id}"]`).count(),
    0,
    'newly created membership appeared before Refresh access reloaded /auth/me'
  );

  const refreshResponsePromise = page.waitForResponse(
    (response) =>
      new URL(response.url()).pathname === '/api/v1/auth/me' &&
      response.request().method() === 'GET' &&
      response.status() === 200,
    { timeout: 10_000 }
  );
  await page.getByRole('button', { name: /Refresh access/i }).click();
  const refreshedAccess = await (await refreshResponsePromise).json();
  assert.ok(
    refreshedAccess.memberships?.some(
      (membership) =>
        membership.establishment_id === establishment.id &&
        membership.establishment_name === establishment.name &&
        membership.role === 'admin'
    ),
    'Refresh access did not include the real API-created admin membership'
  );
  await assertTenantOption(page, establishment.id, establishment.name);
  assert.equal(await tenantSelect.inputValue(), DEMO_ESTABLISHMENT_ID);
}

async function assertEstablishmentCreateRefreshesMembershipSelector(page, frontendBaseUrl) {
  const suffix = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  const establishmentName = `Create Page Tenant ${suffix}`;
  const slug = `create-page-tenant-${suffix}`.replace(/[^a-z0-9-]/g, '-');

  await runPageSseNavigationPhase(page, 'create establishment page navigation', async () => {
    await settleBeforeNavigation(page);
    await page.goto(`${frontendBaseUrl}/establishments/new`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Create establishment');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  });
  await page.locator('#establishment-name').fill(establishmentName);
  await page.locator('#establishment-slug').fill(slug);

  const createResponsePromise = page.waitForResponse(
    (response) =>
      new URL(response.url()).pathname === '/api/v1/establishments' &&
      response.request().method() === 'POST' &&
      response.status() === 201,
    { timeout: 10_000 }
  );
  const refreshResponsePromise = page.waitForResponse(
    (response) =>
      new URL(response.url()).pathname === '/api/v1/auth/me' &&
      response.request().method() === 'GET' &&
      response.status() === 200,
    { timeout: 10_000 }
  );
  let establishment;
  let refreshedAccess;
  await runPageSseNavigationPhase(page, 'create establishment submit navigates to details', async () => {
    await page.getByRole('button', { name: /^Create establishment$/ }).click();
    establishment = await (await createResponsePromise).json();
    refreshedAccess = await (await refreshResponsePromise).json();
    await waitForPath(page, `/establishments/${establishment.id}`);
    await waitForBodyText(page, establishmentName);
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  });

  assert.equal(establishment.name, establishmentName);
  assert.ok(
    refreshedAccess.memberships?.some(
      (membership) =>
        membership.establishment_id === establishment.id &&
        membership.establishment_name === establishmentName &&
        membership.role === 'admin'
    ),
    'Establishment create page did not refresh /auth/me with the new admin membership'
  );

  await assertTenantOption(page, establishment.id, establishmentName);
  assert.equal(
    await page.getByLabel('Active establishment').inputValue(),
    DEMO_ESTABLISHMENT_ID,
    'creating an establishment should not silently switch the active workspace'
  );
}

async function assertTenantSwitchCancel(page, tenantSelect, tenantBFixture) {
  const dialogs = [];
  const originalUrl = page.url();
  const dialogPromise = page.waitForEvent('dialog', { timeout: 5_000 });
  const selectPromise = tenantSelect.selectOption(tenantBFixture.establishmentId);
  const dialog = await dialogPromise;
  dialogs.push(dialog.message());
  await dialog.dismiss();
  await selectPromise;
  await new Promise((resolvePromise) => setTimeout(resolvePromise, 100));
  assert.equal(dialogs.length, 1, 'tenant switch did not open a native confirmation dialog');
  assert.match(dialogs[0], /dashboard/i);
  assert.match(dialogs[0], /discard/i);
  assert.match(dialogs[0], /audio/i);
  assert.equal(await tenantSelect.inputValue(), DEMO_ESTABLISHMENT_ID);
  assert.equal(page.url(), originalUrl, 'cancelled tenant switch changed the current route');
  assert.equal(
    await tenantSelect.evaluate((select) => document.activeElement === select),
    true,
    'cancelled tenant switch did not return focus to the native selector'
  );
}

async function switchTenantAndAccept(page, establishmentId, options = {}) {
  const { expectedConfirm = /dashboard|discard|audio/i, settleBefore = true, waitForPending = true } = options;
  await runPageSseNavigationPhase(page, `tenant select switch to ${establishmentId}`, async () => {
    if (settleBefore) await settleBeforeNavigation(page);
    const dialogPromise = page.waitForEvent('dialog', { timeout: 5_000 });
    const selectPromise = page.getByLabel('Active establishment').selectOption(establishmentId);
    const dialog = await dialogPromise;
    assert.match(dialog.message(), expectedConfirm);
    await dialog.accept();
    await selectPromise;
    if (waitForPending) {
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    }
  });
}

async function switchTenantWithKeyboardAndAccept(page, establishmentId) {
  const tenantSelect = page.getByLabel('Active establishment');
  const initialValue = await tenantSelect.inputValue();
  assert.notEqual(initialValue, establishmentId, 'keyboard tenant switch needs a distinct target tenant');
  const { direction, steps } = await keyboardPathToTenantOption(tenantSelect, establishmentId);
  await runPageSseNavigationPhase(page, `keyboard tenant switch to ${establishmentId}`, async () => {
    await settleBeforeNavigation(page);
    await tenantSelect.focus();
    assert.equal(
      await tenantSelect.evaluate((select) => document.activeElement === select),
      true,
      'tenant selector was not keyboard focusable'
    );
    await page.keyboard.press('Alt+ArrowDown');
    for (let step = 0; step < steps; step += 1) {
      await page.keyboard.press(direction);
    }
    const dialogPromise = page.waitForEvent('dialog', { timeout: 5_000 });
    const actionPromise = page.keyboard.press('Enter');
    const dialog = await dialogPromise;
    assert.match(dialog.message(), /dashboard|discard|audio/i);
    await dialog.accept();
    await actionPromise;
    await waitForPath(page, '/dashboard');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  });
  assert.equal(await page.getByLabel('Active establishment').inputValue(), establishmentId);
}

async function keyboardPathToTenantOption(tenantSelect, establishmentId) {
  const state = await tenantSelect.evaluate((select, targetValue) => ({
    selectedIndex: select.selectedIndex,
    targetIndex: Array.from(select.options).findIndex((option) => option.value === targetValue),
    options: Array.from(select.options).map((option, index) => ({
      index,
      value: option.value,
      label: option.textContent?.replace(/\s+/g, ' ').trim(),
    })),
  }), establishmentId);
  assert.notEqual(
    state.targetIndex,
    -1,
    `keyboard target tenant option not found: ${JSON.stringify(state.options)}`
  );
  const delta = state.targetIndex - state.selectedIndex;
  assert.notEqual(delta, 0, 'keyboard tenant switch needs a distinct target option');
  return {
    direction: delta > 0 ? 'ArrowDown' : 'ArrowUp',
    steps: Math.abs(delta),
  };
}

async function ensureTenantSelected(page, establishmentId) {
  const tenantSelect = page.getByLabel('Active establishment');
  if (await tenantSelect.inputValue() !== establishmentId) {
    await switchTenantAndAccept(page, establishmentId);
  } else if (!new URL(page.url()).pathname.endsWith('/dashboard')) {
    await runPageSseNavigationPhase(page, `ensure tenant ${establishmentId} dashboard navigation`, async () => {
      await settleBeforeNavigation(page);
      await page.goto(new URL('/dashboard', page.url()).toString(), { waitUntil: 'domcontentloaded' });
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
  }
}

async function assertSwitchDiscardsUnsavedRouteState(page, frontendBaseUrl, tenantBFixture) {
  await runPageSseNavigationPhase(page, 'unsaved agent draft page navigation', async () => {
    await settleBeforeNavigation(page);
    await page.goto(`${frontendBaseUrl}/agents/new`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Create AI agent');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  });
  const unsavedAgentName = `Unsaved Tenant Draft ${Date.now()}`;
  await page.locator('#agent-name').fill(unsavedAgentName);
  await page.locator('#agent-description').fill('This draft must be discarded by tenant switching.');

  await switchTenantWithKeyboardAndAccept(page, tenantBFixture.establishmentId);
  await waitForPath(page, '/dashboard');
  await waitForBodyText(page, tenantBFixture.establishmentName);
  await assertActiveTenantRole(page, 'viewer');
  assert.doesNotMatch(await getBodyText(page), new RegExp(escapeRegExp(unsavedAgentName)));
}

async function assertTenantBDataAndViewerRole(page, apiRaw, frontendBaseUrl, tenantBFixture) {
  await runPageSseNavigationPhase(page, 'tenant B leads navigation', async () => {
    await settleBeforeNavigation(page);
    await page.goto(`${frontendBaseUrl}/leads`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, tenantBFixture.lead.name);
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  });
  assert.doesNotMatch(await getBodyText(page), /Marina Costa|Carla Nunes/);

  const bLeads = await apiRaw(`/leads?establishment_id=${tenantBFixture.establishmentId}&limit=50`);
  assert.equal(bLeads.status, 200);
  assert.ok(bLeads.body.items?.some((lead) => lead.id === tenantBFixture.lead.id));

  const deniedWrite = await apiRaw(`/leads?establishment_id=${tenantBFixture.establishmentId}`, {
    method: 'POST',
    body: JSON.stringify({
      phone_e164: '+5511765432100',
      name: 'Tenant B viewer denied write',
      source: 'tenant_switch_smoke',
    }),
  });
  assert.equal(deniedWrite.status, 403, `tenant B viewer lead create returned ${deniedWrite.status}`);

  await runPageSseNavigationPhase(page, 'tenant B read-only agent create navigation', async () => {
    await settleBeforeNavigation(page);
    await page.goto(`${frontendBaseUrl}/agents/new`, { waitUntil: 'domcontentloaded' });
    await waitForBodyText(page, 'Read-only access');
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  });
  assert.equal(await page.getByRole('button', { name: /^Create agent$/ }).count(), 0);
  await captureTenantBScreenshots(page, 'tenant-b-read-only-agent-create', [
    { width: 390, height: 844 },
    { width: 1440, height: 900 },
  ]);
}

async function assertTenantOwnedDetailIsRejected(page, frontendBaseUrl, tenantBFixture) {
  await runPageSseNavigationPhase(page, 'tenant B pasted tenant A call detail URL navigation', async () => {
    await settleBeforeNavigation(page);
    await page.goto(`${frontendBaseUrl}/calls/${DEMO_CALL_ID}`, { waitUntil: 'domcontentloaded' });
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    await page.waitForFunction(
      ({ tenantName, callText }) =>
        document.body.textContent.includes(tenantName) &&
        !document.body.textContent.includes(callText),
      {
        tenantName: tenantBFixture.establishmentName,
        callText: 'Oi, aqui e a Lia da Aurora Energia',
      },
      { timeout: 10_000 }
    );
  });
  assert.doesNotMatch(await getBodyText(page), /Oi, aqui e a Lia da Aurora Energia|Pode sim\. Eu sou Marina Costa/);
}

async function assertLateTenantAReadDoesNotRepaintTenantB(page, frontendBaseUrl, tenantBFixture) {
  await switchTenantAndAccept(page, DEMO_ESTABLISHMENT_ID);
  await waitForBodyText(page, 'Aurora Energia Solar');

  let releaseTenantARead;
  const tenantAReadReleased = new Promise((resolvePromise) => {
    releaseTenantARead = resolvePromise;
  });
  const delayedTenantAReads = [];
  const delayTenantARead = async (route) => {
    if (route.request().method() === 'GET') {
      delayedTenantAReads.push(route.request().url());
      const response = await route.fetch();
      await tenantAReadReleased;
      await route.fulfill({ response });
      return;
    }
    await route.continue();
  };

  await page.route(`**/api/v1/leads?*establishment_id=${DEMO_ESTABLISHMENT_ID}*`, delayTenantARead);
  try {
    const tenantALeadsStarted = page.waitForRequest(
      (request) => {
        const url = new URL(request.url());
        return url.pathname === '/api/v1/leads' && url.searchParams.get('establishment_id') === DEMO_ESTABLISHMENT_ID;
      },
      { timeout: 10_000 }
    );
    await runPageSseNavigationPhase(page, 'tenant A leads SPA navigation with held read', async () => {
      await settleBeforeNavigation(page);
      await page.getByRole('link', { name: /^Leads$/ }).click();
      await tenantALeadsStarted;
    });
    assert.ok(delayedTenantAReads.length > 0, 'tenant A lead read was not held by the regression route');

    await switchTenantAndAccept(page, tenantBFixture.establishmentId, {
      settleBefore: false,
      waitForPending: false,
    });
    await waitForPath(page, '/dashboard');
    await runPageSseNavigationPhase(page, 'tenant B leads SPA navigation before late A response', async () => {
      // The old A read intentionally remains pending until B's data is visible.
      await page.getByRole('link', { name: /^Leads$/ }).click();
      await waitForBodyText(page, tenantBFixture.lead.name);
    });
    releaseTenantARead();
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
    assert.doesNotMatch(await getBodyText(page), /Marina Costa|Carla Nunes/);
  } finally {
    releaseTenantARead();
    await page.unroute(`**/api/v1/leads?*establishment_id=${DEMO_ESTABLISHMENT_ID}*`, delayTenantARead);
  }
}

async function assertPendingMutationBlocksTenantSwitch(page, frontendBaseUrl, tenantBFixture) {
  await switchTenantAndAccept(page, DEMO_ESTABLISHMENT_ID);
  await waitForBodyText(page, 'Aurora Energia Solar');

  let releaseMutation;
  const mutationReleased = new Promise((resolvePromise) => {
    releaseMutation = resolvePromise;
  });
  const delayAgentCreate = async (route) => {
    if (route.request().method() !== 'POST') {
      await route.continue();
      return;
    }
    await mutationReleased;
    await route.continue();
  };
  await page.route(`**/api/v1/establishments/${DEMO_ESTABLISHMENT_ID}/agents`, delayAgentCreate);
  try {
    await runPageSseNavigationPhase(page, 'pending mutation agent create navigation', async () => {
      await settleBeforeNavigation(page);
      await page.goto(`${frontendBaseUrl}/agents/new`, { waitUntil: 'domcontentloaded' });
      await waitForBodyText(page, 'Create AI agent');
      await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    });
    const agentName = `Pending Tenant Switch Agent ${Date.now()}`;
    await page.locator('#agent-name').fill(agentName);
    await page.locator('#agent-description').fill('Pending mutation tenant-switch guard coverage.');
    const createStarted = page.waitForRequest(
      (request) =>
        request.method() === 'POST' &&
        new URL(request.url()).pathname === `/api/v1/establishments/${DEMO_ESTABLISHMENT_ID}/agents`,
      { timeout: 10_000 }
    );
    await page.getByRole('button', { name: /^Create agent$/ }).click();
    await createStarted;

    const tenantSelect = page.getByLabel('Active establishment');
    await page.waitForFunction(
      (labelText) => {
        const select = [...document.querySelectorAll('select')].find((candidate) =>
          Array.from(candidate.labels ?? []).some((label) => label.textContent?.includes(labelText))
        );
        return select?.disabled === true;
      },
      'Active establishment',
      { timeout: 5_000 }
    );
    assert.equal(await tenantSelect.isDisabled(), true, 'tenant selector stayed enabled during a pending mutation');
    await assert.rejects(
      tenantSelect.selectOption(tenantBFixture.establishmentId, { timeout: 500 }),
      /Element is not enabled|Timeout/
    );
    assert.equal(await tenantSelect.inputValue(), DEMO_ESTABLISHMENT_ID);
    assert.match(page.url(), /\/agents\/new$/);

    const responsePromise = page.waitForResponse(
      (responseToCheck) =>
        responseToCheck.request().method() === 'POST' &&
        new URL(responseToCheck.url()).pathname === `/api/v1/establishments/${DEMO_ESTABLISHMENT_ID}/agents`,
      { timeout: 10_000 }
    );
    releaseMutation();
    const response = await responsePromise;
    assert.equal(response.status(), 201);
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  } finally {
    releaseMutation();
    await page.unroute(`**/api/v1/establishments/${DEMO_ESTABLISHMENT_ID}/agents`, delayAgentCreate);
  }
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

async function captureTenantBScreenshots(page, basename, viewports = [
  { width: 390, height: 844 },
  { width: 768, height: 1024 },
  { width: 1440, height: 900 },
]) {
  if (!artifactDir) return;
  const originalViewport = page.viewportSize();
  try {
    await mkdir(artifactDir, { recursive: true });
    for (const viewport of viewports) {
      await page.setViewportSize(viewport);
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.evaluate(() => new Promise((resolveFrame) => requestAnimationFrame(resolveFrame)));
      await page.screenshot({
        path: join(artifactDir, `${basename}-${viewport.width}.png`),
        fullPage: true,
      });
    }
  } finally {
    await page.setViewportSize(originalViewport);
  }
}

async function verifyApiLogin(apiBaseUrl, email) {
  const loginResponse = await fetch(`${apiBaseUrl}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password: DEMO_PASSWORD }),
  });
  const loginBody = await loginResponse.text();
  assert.equal(loginResponse.status, 200, `${email} login failed: ${loginBody}`);
  const login = JSON.parse(loginBody);

  const meResponse = await fetch(`${apiBaseUrl}/auth/me`, {
    headers: { Authorization: `Bearer ${login.access_token}` },
  });
  const meBody = await meResponse.text();
  assert.equal(meResponse.status, 200, `${email} /auth/me failed: ${meBody}`);
  const me = JSON.parse(meBody);
  assert.equal(me.user.email, email);
  assert.ok(
    me.memberships?.some((membership) => membership.establishment_id === DEMO_ESTABLISHMENT_ID),
    `${email} missing demo establishment membership`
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

async function checkRoute(productDefects, completedChecks, page, sseMonitor, url, expectedText) {
  const label = new URL(url).pathname;
  try {
    await expectRouteText(page, sseMonitor, url, expectedText);
    await checkResponsiveRoute(page, label);
    completedChecks.push(label);
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: label,
      expectedText,
      page,
      error,
    }));
  }
}

function inspectInitialBundle(result) {
  const outputs = (Array.isArray(result) ? result : [result]).flatMap((item) => item.output);
  const chunks = new Map(outputs.filter((item) => item.type === 'chunk').map((item) => [item.fileName, item]));
  const entry = [...chunks.values()].find((chunk) => chunk.isEntry);
  assert.ok(entry, 'production build has no entry chunk');
  const initialFiles = new Set();
  const visit = (name) => {
    if (initialFiles.has(name)) return;
    const chunk = chunks.get(name);
    assert.ok(chunk, `missing static chunk ${name}`);
    initialFiles.add(name);
    chunk.imports.forEach(visit);
  };
  visit(entry.fileName);
  const initial = [...initialFiles].map((name) => chunks.get(name));
  return {
    initialFiles: [...initialFiles],
    initialBytes: initial.reduce((sum, chunk) => sum + Buffer.byteLength(chunk.code), 0),
    totalBytes: [...chunks.values()].reduce((sum, chunk) => sum + Buffer.byteLength(chunk.code), 0),
    chunkCount: chunks.size,
    eagerOperationalModules: initial.flatMap((chunk) => Object.keys(chunk.modules)).filter(
      (id) => id.includes('/src/pages/') && !id.includes('/src/pages/auth/')
    ),
  };
}

async function checkResponsiveRoute(page, label) {
  const originalViewport = page.viewportSize();
  const failures = [];
  try {
    if (label === '/dashboard') await hoverDashboardChart(page);
    for (const viewport of [{ width: 390, height: 844 }, { width: 768, height: 1024 }, { width: 1440, height: 900 }]) {
      await page.setViewportSize(viewport);
      await page.evaluate(() => new Promise((resolveFrame) => requestAnimationFrame(resolveFrame)));
      if (label === '/dashboard') {
        // ResizeObserver delivery and React rendering occur after layout. Wait
        // for the chart's own measured viewport, not for overflow to disappear.
        await page.waitForFunction(() => {
          const container = document.querySelector('.dashboard-chart .recharts-responsive-container');
          const surface = document.querySelector('.dashboard-chart .recharts-surface');
          return container && surface && Math.abs(
            container.getBoundingClientRect().width - surface.getBoundingClientRect().width
          ) <= 1;
        }, null, { timeout: 5_000 });
      }
      const geometry = await page.evaluate(() => {
        const main = document.querySelector('main');
        const rect = main.getBoundingClientRect();
        return {
          viewport: window.innerWidth,
          documentWidth: document.documentElement.scrollWidth,
          main: { left: rect.left, right: rect.right, width: rect.width },
          rootOverflow: getComputedStyle(document.documentElement).overflowX,
          bodyOverflow: getComputedStyle(document.body).overflowX,
          mainOverflow: getComputedStyle(main).overflowX,
          chartElements: [...main.querySelectorAll('.dashboard-chart, .dashboard-chart__canvas, .recharts-responsive-container, .recharts-surface, .recharts-tooltip-wrapper')]
            .map((element) => ({
              className: element.getAttribute('class'),
              left: element.getBoundingClientRect().left,
              right: element.getBoundingClientRect().right,
              width: element.getBoundingClientRect().width,
              visibility: getComputedStyle(element).visibility,
              transform: getComputedStyle(element).transform,
            })),
          overflowingElements: [...main.querySelectorAll('*')]
            .filter((element) => !element.closest('.table-scroll') && element.getBoundingClientRect().right > window.innerWidth + 1)
            .slice(0, 15)
            .map((element) => ({
              tag: element.tagName,
              className: element.getAttribute('class'),
              right: element.getBoundingClientRect().right,
              width: element.getBoundingClientRect().width,
              minWidth: getComputedStyle(element).minWidth,
              overflowX: getComputedStyle(element).overflowX,
            })),
        };
      });
      layoutMeasurements.push({ route: label, ...viewport, ...geometry });
      if (artifactDir && ['/dashboard', `/agents/${DEMO_AGENT_ID}/config`, '/leads', `/calls/${DEMO_CALL_ID}`].includes(label)) {
        if (label === '/dashboard') {
          await page.waitForFunction(() => {
            const path = document.querySelector('.dashboard-chart .recharts-line-curve');
            if (!path) return false;
            const dash = getComputedStyle(path).strokeDasharray;
            return dash === 'none' || Number.parseFloat(dash) >= path.getTotalLength() - 1;
          }, null, { timeout: 5_000 });
        }
        await page.evaluate(() => window.scrollTo(0, 0));
        await page.evaluate(() => new Promise((resolveFrame) => requestAnimationFrame(resolveFrame)));
        await mkdir(artifactDir, { recursive: true });
        await page.screenshot({ path: join(artifactDir, `${label.replaceAll('/', '_')}-${viewport.width}.png`), fullPage: true });
      }
      if (geometry.documentWidth > viewport.width + 1 || geometry.main.right > viewport.width + 1 || geometry.main.left < 0 || geometry.main.width <= 0) {
        failures.push(geometry);
      }
      assert.ok(!['hidden', 'clip'].includes(geometry.rootOverflow), 'root overflow must not be concealed');
      assert.ok(!['hidden', 'clip'].includes(geometry.bodyOverflow), 'body overflow must not be concealed');
      assert.ok(!['hidden', 'clip'].includes(geometry.mainOverflow), 'main content must not be clipped');
      if (label === '/dashboard') {
        await hoverDashboardChart(page);
        const tooltip = await page.locator('.dashboard-chart .recharts-tooltip-wrapper').boundingBox();
        assert.ok(tooltip && tooltip.x >= 0 && tooltip.x + tooltip.width <= viewport.width + 1,
          `visible dashboard tooltip must fit viewport: ${JSON.stringify(tooltip)}`);
      }
    }
    assert.deepEqual(failures, [], `${label} overflows responsive viewports: ${JSON.stringify(failures)}`);
  } finally {
    await page.setViewportSize(originalViewport);
  }
}

async function hoverDashboardChart(page) {
  const chart = page.locator('.dashboard-chart .recharts-wrapper');
  await chart.scrollIntoViewIfNeeded();
  const box = await chart.boundingBox();
  assert.ok(box && box.width > 100, 'dashboard chart must have usable width');
  await chart.hover({ position: { x: box.width - 20, y: box.height / 2 } });
  await page.waitForFunction(() => {
    const tooltip = document.querySelector('.dashboard-chart .recharts-tooltip-wrapper');
    return tooltip && getComputedStyle(tooltip).visibility === 'visible' && tooltip.textContent.includes('calls');
  }, null, { timeout: 5_000 });
}

async function expectRouteText(page, sseMonitor, url, expectedText) {
  let lastError;
  for (let attempt = 1; attempt <= 2; attempt += 1) {
    try {
      await runExpectedSseNavigationPhase(
        sseMonitor,
        `${new URL(page.url()).pathname || '<initial>'} -> ${new URL(url).pathname}`,
        async () => {
          await page.goto(url, { waitUntil: 'domcontentloaded' });
          for (const text of expectedText) {
            await waitForBodyText(page, text);
          }
          await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
        }
      );
      return;
    } catch (error) {
      lastError = error;
      if (await getBodyText(page)) {
        throw error;
      }
      await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
    }
  }
  throw lastError;
}

async function runExpectedSseNavigationPhase(sseMonitor, label, action) {
  assert.equal(sseMonitor.activePhase, null, 'nested SSE navigation phases are not supported');
  const phase = {
    label,
    ticketRequestsBefore: sseMonitor.ticketRequests,
    streamRequestsBefore: sseMonitor.streamRequests,
    ticketAborts: [],
    streamAborts: [],
    consoleErrors: [],
  };
  sseMonitor.activePhase = phase;
  try {
    await action();
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 100));
  } finally {
    phase.ticketRequestsAfter = sseMonitor.ticketRequests;
    phase.streamRequestsAfter = sseMonitor.streamRequests;
    sseMonitor.navigationPhases.push(phase);
    sseMonitor.activePhase = null;
  }
}

async function runPageSseNavigationPhase(page, label, action) {
  const sseMonitor = page.sseMonitorForSmoke;
  if (!sseMonitor) {
    await action();
    return;
  }
  await runExpectedSseNavigationPhase(sseMonitor, label, action);
}

async function settleBeforeNavigation(page) {
  await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  await page.waitForLoadState('load', { timeout: 5_000 }).catch(() => {});
}

async function assertSseSteadyState(page, sseMonitor) {
  const beforeTickets = sseMonitor.ticketRequests;
  const beforeStreams = sseMonitor.streamRequests;
  await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  await new Promise((resolvePromise) => setTimeout(resolvePromise, 750));
  await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
  assert.equal(
    sseMonitor.ticketRequests,
    beforeTickets,
    `dashboard idle state requested new SSE tickets: before=${beforeTickets} after=${sseMonitor.ticketRequests}`
  );
  assert.equal(
    sseMonitor.streamRequests,
    beforeStreams,
    `dashboard idle state opened new SSE streams: before=${beforeStreams} after=${sseMonitor.streamRequests}`
  );
}

function assertSseNavigationPhases(sseMonitor) {
  const invalidPhases = sseMonitor.navigationPhases.filter(
    (phase) =>
      phase.ticketAborts.length > 1 ||
      phase.streamAborts.length > 1 ||
      phase.consoleErrors.length > 1
  );
  assert.deepEqual(
    invalidPhases,
    [],
    `unexpected SSE churn during navigation phases: ${JSON.stringify(invalidPhases, null, 2)}`
  );
}

async function writeDashboardReloadDiagnostic({
  reproduced,
  errorMessage,
  page,
  pendingApiRequests,
  pendingApiRequestContexts,
  requestTimeline,
  sseMonitor,
  backendLogs,
}) {
  const now = diagnosticNowMs();
  const pending = [...pendingApiRequests].map((request) => {
    const context = pendingApiRequestContexts.get(request);
    return {
      method: request.method(),
      path: sanitizePath(request.url()),
      resourceType: request.resourceType(),
      startedOnPath: context?.startedOnPath,
      phase: context?.phase,
      ageMs: context?.atMs === undefined ? undefined : now - context.atMs,
    };
  });
  const diagnostic = {
    capturedAtMs: now,
    phase: 'dashboard reload after auth/me',
    reproduced,
    errorMessage: redactDiagnosticText(errorMessage),
    currentPath: new URL(page.url()).pathname,
    pendingApiRequests: pending,
    requestTimelineTail: requestTimeline.slice(-180),
    sseMonitor: {
      navigationPhases: sseMonitor.navigationPhases,
      ticketRequests: sseMonitor.ticketRequests,
      streamRequests: sseMonitor.streamRequests,
      unexpectedErrorCount: sseMonitor.unexpectedErrors.length,
    },
    backendStdoutTail: redactBackendAccessLogs(backendLogs.stdout),
    backendStderrTail: redactBackendAccessLogs(backendLogs.stderr),
  };
  await writeFile(dashboardReloadDiagnosticPath, `${JSON.stringify(diagnostic, null, 2)}\n`);
}

async function checkLeadImport(productDefects, completedChecks, page, api, frontendBaseUrl) {
  try {
    await page.goto(`${frontendBaseUrl}/leads/import`, { waitUntil: 'domcontentloaded' });
    await page.locator('input[type="file"]').setInputFiles({
      name: 'product-smoke-leads.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(
        [
          'Full Name,Mobile,Email,Origin,Notes',
          [
            csvCell(IMPORTED_LEAD_NAME),
            IMPORTED_LEAD_PHONE,
            'browser-import@example.com',
            'browser_smoke',
            csvCell(IMPORTED_LEAD_NOTES),
          ].join(','),
        ].join('\n')
      ),
    });
    await waitForBodyText(page, IMPORTED_LEAD_NAME);
    await page.getByRole('button', { name: 'Continue' }).click();
    await waitForBodyText(page, 'Review import readiness');
    await page.getByRole('button', { name: /Validate & Continue/i }).click();
    await waitForBodyText(page, '1 valid leads ready to import');
    await page.getByRole('button', { name: /Import 1 leads/i }).click();

    await page.waitForResponse(
      (response) => response.url().includes('/api/v1/leads/import') && response.status() < 300,
      { timeout: 10_000 }
    );

    const imported = await waitForImportedLead(api);
    assert.equal(imported.name, IMPORTED_LEAD_NAME);
    assert.equal(imported.phone_e164, IMPORTED_LEAD_PHONE);
    assert.equal(imported.source, 'browser_smoke');
    assert.equal(imported.notes, IMPORTED_LEAD_NOTES);

    // Successful import navigates itself. A second page.goto would cancel
    // the list request started by that real user-facing transition.
    await waitForPath(page, '/leads');
    await waitForBodyText(page, IMPORTED_LEAD_NAME);
    await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
    completedChecks.push('real multipart CSV import creates and displays Browser Import Lead');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/leads/import',
      expectedText: [IMPORTED_LEAD_NAME, IMPORTED_LEAD_PHONE],
      page,
      error,
    }));
  }
}

async function checkApiKeyLifecycle(productDefects, completedChecks, page, api, apiRaw, sseMonitor, frontendBaseUrl) {
  const keyName = `${API_KEY_SMOKE_NAME} ${Date.now()}`;
  const listRoute = '**/api/v1/api-keys?*';
  const delayListRefetch = async (route) => {
    // Exercise a real list response that arrives after the mutation's API readback.
    if (route.request().method() === 'GET') {
      await new Promise((resolvePromise) => setTimeout(resolvePromise, 300));
    }
    await route.continue();
  };
  try {
    await runExpectedSseNavigationPhase(
      sseMonitor,
      `${new URL(page.url()).pathname || '<initial>'} -> /settings/api-keys lifecycle`,
      async () => {
        await page.goto(`${frontendBaseUrl}/settings/api-keys`, { waitUntil: 'domcontentloaded' });
        await waitForBodyText(page, 'API Keys');
        await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
      }
    );

    await page.route(listRoute, delayListRefetch);

    await page.getByRole('button', { name: /Generate Key/i }).click();
    await page.locator('#keyName').fill(keyName);
    await page.locator('#rateLimit').fill('42');
    await page.locator('#expiry').fill('30');
    const main = page.getByRole('main');
    await main.getByText('Calls', { exact: true }).click();
    await main.getByText('Reports', { exact: true }).click();

    const createResponsePromise = page.waitForResponse(
      (response) =>
        response.url().includes('/api/v1/api-keys') &&
        response.request().method() === 'POST' &&
        !response.url().includes('/rotate') &&
        response.status() === 201,
      { timeout: 10_000 }
    );
    await page.getByRole('button', { name: /Generate Key/i }).last().click();
    const createdKey = await (await createResponsePromise).json();
    assertApiKeySecretResponse(createdKey, { expectedName: keyName });
    await waitForBodyText(page, 'Copy this key now');
    await waitForBodyText(page, createdKey.key);
    await assertExternalApiKeyCanReadCalls(apiRaw, createdKey.key);

    await page.getByRole('button', { name: 'Done' }).click();
    await waitForBodyText(page, keyName);
    await waitForApiKeyRow(page, keyName, createdKey.key_prefix, true);
    await assertApiKeyListMetadata(api, createdKey.id, {
      expectedName: keyName,
      expectedPrefix: createdKey.key_prefix,
      expectedStatus: 'active',
      expectedActive: true,
      expectedRateLimit: 42,
    });

    let row = page.locator('tr').filter({ hasText: keyName });
    await row.getByRole('switch').click();
    await waitForApiKeyStatus(api, createdKey.id, 'disabled');
    await waitForApiKeyRow(page, keyName, createdKey.key_prefix, false);
    await assertExternalApiKeyRejected(apiRaw, createdKey.key, {
      status: 401,
      code: 'api_key_inactive',
      label: 'disabled API key',
    });

    row = page.locator('tr').filter({ hasText: keyName });
    await row.getByRole('switch').click();
    await waitForApiKeyStatus(api, createdKey.id, 'active');
    await waitForApiKeyRow(page, keyName, createdKey.key_prefix, true);
    await assertExternalApiKeyCanReadCalls(apiRaw, createdKey.key);

    row = page.locator('tr').filter({ hasText: keyName });
    const rotateResponsePromise = page.waitForResponse(
      (response) =>
        response.url().includes(`/api/v1/api-keys/${createdKey.id}/rotate`) &&
        response.request().method() === 'POST' &&
        response.status() === 200,
      { timeout: 10_000 }
    );
    await row.locator('button[title="Rotate key"]').click();
    const rotatedKey = await (await rotateResponsePromise).json();
    assertApiKeySecretResponse(rotatedKey, { expectedName: keyName });
    assert.notEqual(rotatedKey.key, createdKey.key, 'rotating an API key returned the original secret');
    assert.notEqual(rotatedKey.key_prefix, createdKey.key_prefix, 'rotating an API key did not change the prefix');
    await waitForBodyText(page, rotatedKey.key);
    await assertExternalApiKeyRejected(apiRaw, createdKey.key, {
      status: 401,
      code: 'api_key_invalid',
      label: 'rotated old API key',
    });
    await assertExternalApiKeyCanReadCalls(apiRaw, rotatedKey.key);
    await page.getByRole('button', { name: 'Done' }).click();
    await waitForApiKeyRow(page, keyName, rotatedKey.key_prefix, true);
    await assertApiKeyListMetadata(api, createdKey.id, {
      expectedName: keyName,
      expectedPrefix: rotatedKey.key_prefix,
      expectedStatus: 'active',
      expectedActive: true,
      expectedRateLimit: 42,
    });

    row = page.locator('tr').filter({ hasText: keyName });
    await row.locator('button').last().click();
    await waitForBodyText(page, 'Revoke API Key?');
    await page.getByRole('button', { name: /^Revoke$/ }).click();
    await waitForApiKeyStatus(api, createdKey.id, 'revoked');
    await waitForApiKeyRow(page, keyName, rotatedKey.key_prefix, false);
    await assertExternalApiKeyRejected(apiRaw, rotatedKey.key, {
      status: 401,
      code: 'api_key_inactive',
      label: 'revoked API key',
    });
    const rotateRevoked = await apiRaw(
      `/api-keys/${createdKey.id}/rotate?establishment_id=${DEMO_ESTABLISHMENT_ID}`,
      { method: 'POST' }
    );
    assert.equal(rotateRevoked.status, 409, `rotating a revoked API key returned ${rotateRevoked.status}`);
    assert.equal(rotateRevoked.body?.detail?.code, 'api_key_revoked');

    completedChecks.push('API key create/toggle/rotate/revoke UI flow has API readback and secret-once checks');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/settings/api-keys',
      expectedText: [keyName, 'API Key Created', 'Revoke API Key?'],
      page,
      error,
    }));
  } finally {
    await page.unroute(listRoute, delayListRefetch);
  }
}

async function waitForApiKeyRow(page, keyName, prefix, active) {
  const row = page.locator('tr').filter({ hasText: keyName });
  await row.getByText(`${prefix}...`, { exact: true }).waitFor({ state: 'visible' });
  await row.locator(`[role="switch"][aria-checked="${active}"]`).waitFor({ state: 'visible' });
  await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
}

async function checkAgentPublicationWorkflow(
  productDefects,
  completedChecks,
  page,
  browser,
  api,
  apiRaw,
  backendApiBaseUrl,
  badResponses,
  consoleErrors,
  sseMonitor,
  frontendBaseUrl
) {
  const suffix = Date.now();
  const agentName = `${AGENT_PUBLICATION_SMOKE_NAME} ${suffix}`;
  const firstPrompt = `First browser publication prompt ${suffix}`;
  const secondPrompt = `Second browser publication prompt ${suffix}`;
  const thirdPrompt = `Third browser publication prompt ${suffix}`;

  try {
    await runExpectedSseNavigationPhase(
      sseMonitor,
      `${new URL(page.url()).pathname || '<initial>'} -> /agents/new publication`,
      async () => {
        await page.goto(`${frontendBaseUrl}/agents/new`, { waitUntil: 'domcontentloaded' });
        await waitForBodyText(page, 'Create AI agent');
        await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
      }
    );

    await page.locator('#agent-name').fill(agentName);
    await page.locator('#agent-description').fill('Created by the browser publication smoke.');
    assert.equal(
      await page.locator('#agent-type').count(),
      0,
      'new agent UI still exposes ignored agent_type selector'
    );

    const createAgentResponsePromise = page.waitForResponse(
      (response) =>
        response.url().includes(`/api/v1/establishments/${DEMO_ESTABLISHMENT_ID}/agents`) &&
        response.request().method() === 'POST' &&
        response.status() === 201,
      { timeout: 10_000 }
    );
    await page.getByRole('button', { name: /^Create agent$/ }).click();
    const createdAgent = await (await createAgentResponsePromise).json();
    await page.waitForURL(new RegExp(`/agents/${createdAgent.id}/config$`), { timeout: 10_000 });
    await waitForBodyText(page, 'No active prompt version is configured.');
    await waitForBodyText(page, 'Draft a version');

    await page.locator('#version-name').fill('browser-v1');
    await page.locator('#version-prompt').fill(firstPrompt);
    await page.locator('#model-provider').fill('openai');
    await page.locator('#model-name').fill('gpt-4.1-mini');
    await page.locator('#model-temperature').fill('0.2');
    await page.locator('#model-max-tokens').fill('2048');

    const firstDraft = await saveAgentDraft(page);
    assert.equal(firstDraft.name, 'browser-v1');
    assert.equal(firstDraft.status, 'draft');
    assert.equal(firstDraft.prompt, firstPrompt);
    assert.deepEqual(firstDraft.tools_config.runtime_tools.allowlist, []);
    assert.equal(firstDraft.tools_config.runtime_tools.writes_enabled, false);
    await waitForBodyText(page, 'Draft browser-v1 saved');

    let createdReadback = await api(`/agents/${createdAgent.id}`);
    assert.equal(createdReadback.active_version_id, null);

    await publishVersionFromUi(page, firstDraft.id);
    createdReadback = await api(`/agents/${createdAgent.id}`);
    assert.equal(createdReadback.active_version_id, firstDraft.id);
    let versions = await api(`/agents/${createdAgent.id}/versions`);
    assert.equal(versions.find((version) => version.id === firstDraft.id)?.status, 'published');
    await waitForBodyText(page, `Active version id: ${firstDraft.id}`);

    await page.locator('#version-name').fill('browser-v2');
    await page.locator('#version-prompt').fill(secondPrompt);
    await page.locator('#tools-json').fill(
      JSON.stringify(
        {
          runtime_tools: {
            allowlist: 'get_customer_by_phone',
            writes_enabled: false,
            schema_hashes: {},
          },
        },
        null,
        2
      )
    );
    const invalidDraftResponsePromise = page.waitForResponse(
      (response) =>
        /^\/api\/v1\/agents\/[^/]+\/versions$/.test(new URL(response.url()).pathname) &&
        response.request().method() === 'POST' &&
        response.status() === 422,
      { timeout: 10_000 }
    );
    await page.getByRole('button', { name: /Save draft/i }).click();
    const invalidDraftResponse = await invalidDraftResponsePromise;
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 100));
    removeExpectedVersionCreateDiagnostics({
      badResponses,
      consoleErrors,
      response: invalidDraftResponse,
    });
    await waitForBodyText(page, 'API Error: 422');
    assert.equal(await page.locator('#version-prompt').inputValue(), secondPrompt);
    assert.match(await page.locator('#tools-json').inputValue(), /"allowlist": "get_customer_by_phone"/);

    await page.locator('#tools-json').fill(
      JSON.stringify(
        {
          runtime_tools: {
            allowlist: null,
            writes_enabled: false,
            schema_hashes: {},
          },
        },
        null,
        2
      )
    );
    const secondDraft = await saveAgentDraft(page);
    assert.equal(secondDraft.name, 'browser-v2');
    assert.equal(secondDraft.prompt, secondPrompt);
    assert.equal(secondDraft.tools_config.runtime_tools.allowlist, null);
    assert.equal(secondDraft.tools_config.runtime_tools.writes_enabled, false);

    await publishVersionFromUi(page, secondDraft.id);
    createdReadback = await api(`/agents/${createdAgent.id}`);
    assert.equal(createdReadback.active_version_id, secondDraft.id);
    versions = await api(`/agents/${createdAgent.id}/versions`);
    assert.equal(versions.find((version) => version.id === firstDraft.id)?.status, 'archived');
    assert.equal(versions.find((version) => version.id === secondDraft.id)?.status, 'published');

    await page.locator('#version-name').fill('browser-v3');
    await page.locator('#version-prompt').fill(thirdPrompt);
    await page.locator('#tools-json').fill(
      JSON.stringify(
        {
          runtime_tools: {
            allowlist: [],
            writes_enabled: true,
            schema_hashes: {
              get_customer_by_phone: 'schema-v3-read',
              create_task: 'schema-v3-write',
            },
          },
        },
        null,
        2
      )
    );
    const thirdDraft = await saveAgentDraft(page);
    assert.equal(thirdDraft.name, 'browser-v3');
    assert.equal(thirdDraft.prompt, thirdPrompt);
    assert.deepEqual(thirdDraft.tools_config.runtime_tools.allowlist, []);
    assert.equal(thirdDraft.tools_config.runtime_tools.writes_enabled, true);
    assert.deepEqual(thirdDraft.tools_config.runtime_tools.schema_hashes, {
      get_customer_by_phone: 'schema-v3-read',
      create_task: 'schema-v3-write',
    });

    await publishVersionFromUi(page, thirdDraft.id);
    createdReadback = await api(`/agents/${createdAgent.id}`);
    assert.equal(createdReadback.active_version_id, thirdDraft.id);

    await rollbackVersionFromUi(page, firstDraft.id);
    createdReadback = await api(`/agents/${createdAgent.id}`);
    assert.equal(createdReadback.active_version_id, firstDraft.id);
    versions = await api(`/agents/${createdAgent.id}/versions`);
    const activeAfterRollback = versions.find((version) => version.id === firstDraft.id);
    assert.equal(activeAfterRollback?.status, 'published');
    assert.equal(activeAfterRollback?.prompt, firstPrompt);
    assert.deepEqual(activeAfterRollback?.tools_config.runtime_tools.allowlist, []);
    assert.equal(activeAfterRollback?.tools_config.runtime_tools.writes_enabled, false);

    const operatorToken = await loginAndReturnToken(backendApiBaseUrl, OPERATOR_LOGIN);
    const operatorContext = await browser.newContext();
    const operatorPage = await operatorContext.newPage();
    try {
      await installLocalOnlyAssetRoutes(operatorPage);
      await operatorPage.goto(`${frontendBaseUrl}/login`, { waitUntil: 'domcontentloaded' });
      await operatorPage.locator('input[type="email"]').fill(OPERATOR_LOGIN);
      await operatorPage.locator('input[type="password"]').fill(DEMO_PASSWORD);
      await operatorPage.getByRole('button', { name: /sign in/i }).click();
      await operatorPage.waitForURL('**/dashboard', { timeout: 10_000 });
      await operatorPage.goto(`${frontendBaseUrl}/agents/${createdAgent.id}/config`, {
        waitUntil: 'domcontentloaded',
      });
      await waitForBodyText(operatorPage, 'Read-only access');
      assert.equal(await operatorPage.getByRole('button', { name: /Save draft/i }).count(), 0);
      assert.equal(await operatorPage.getByRole('button', { name: /^Publish$/ }).count(), 0);
      assert.equal(await operatorPage.getByRole('button', { name: /Roll back/i }).count(), 0);
    } finally {
      await operatorContext.close();
    }

    const operatorApi = makeRawApiClient(backendApiBaseUrl, operatorToken);
    const denied = await operatorApi(`/agents/${createdAgent.id}/versions`, {
      method: 'POST',
      body: JSON.stringify({
        name: 'operator-denied',
        prompt: 'operator should not be able to create drafts',
      }),
    });
    assert.equal(denied.status, 403, `operator draft create returned ${denied.status}`);

    const crossTenantDenied = await apiRaw(`/agents/${createdAgent.id}/versions`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${operatorToken}` },
      body: JSON.stringify({
        name: 'operator-denied-cross-client',
        prompt: 'operator should not be able to create drafts',
      }),
    });
    assert.equal(crossTenantDenied.status, 403);

    completedChecks.push('agent create/draft/publish/null-to-empty-policy/rollback UI flow has API readback and operator denial');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/agents publication workflow',
      expectedText: [agentName, firstPrompt, secondPrompt, thirdPrompt, 'Read-only access'],
      page,
      error,
    }));
  }
}

function removeExpectedVersionCreateDiagnostics({ badResponses, consoleErrors, response }) {
  const path = new URL(response.url()).pathname;
  const index = badResponses.findIndex(
    (entry) =>
      entry.status === response.status() &&
      entry.path === path &&
      entry.body.includes('runtime_tools')
  );
  if (index !== -1) {
    badResponses.splice(index, 1);
  }
  const consoleIndex = consoleErrors.findIndex(
    (entry) =>
      entry.text.includes(`status of ${response.status()}`) &&
      entry.location?.url &&
      entry.location.url === path
  );
  if (consoleIndex !== -1) {
    consoleErrors.splice(consoleIndex, 1);
  }
}

async function saveAgentDraft(page) {
  const responsePromise = page.waitForResponse(
    (response) =>
      /^\/api\/v1\/agents\/[^/]+\/versions$/.test(new URL(response.url()).pathname) &&
      response.request().method() === 'POST' &&
      response.status() === 201,
    { timeout: 10_000 }
  );
  await page.getByRole('button', { name: /Save draft/i }).click();
  return (await responsePromise).json();
}

async function publishVersionFromUi(page, versionId) {
  const responsePromise = page.waitForResponse(
    (response) =>
      response.url().includes(`/api/v1/agents/`) &&
      response.url().includes(`/versions/${versionId}/publish`) &&
      response.request().method() === 'POST' &&
      response.status() === 200,
    { timeout: 10_000 }
  );
  await page
    .getByTestId(`agent-version-${versionId}`)
    .getByRole('button', { name: /^Publish$/ })
    .click();
  return (await responsePromise).json();
}

async function rollbackVersionFromUi(page, versionId) {
  const responsePromise = page.waitForResponse(
    (response) =>
      response.url().includes(`/api/v1/agents/`) &&
      response.url().includes(`/versions/${versionId}/rollback`) &&
      response.request().method() === 'POST' &&
      response.status() === 200,
    { timeout: 10_000 }
  );
  await page
    .getByTestId(`agent-version-${versionId}`)
    .getByRole('button', { name: /Roll back/i })
    .click();
  return (await responsePromise).json();
}

async function checkLeadPaginationAndFreshSelection(productDefects, completedChecks, page, sseMonitor, api, frontendBaseUrl) {
  try {
    const createdLeads = [];
    for (let index = 1; index <= 100; index += 1) {
      const padded = String(index).padStart(3, '0');
      const lead = await api(`/leads?establishment_id=${DEMO_ESTABLISHMENT_ID}`, {
        method: 'POST',
        body: JSON.stringify({
          phone_e164: `+55118888${String(index).padStart(4, '0')}`,
          name: `Paged Smoke Lead ${padded}`,
          email: `paged-${padded}@demo.opencall.example.com`,
          source: 'pagination_smoke',
          notes: 'Created by product browser smoke pagination coverage.',
        }),
      });
      createdLeads.push(lead);
    }

    const statusLead = createdLeads.at(-1);
    assert.ok(statusLead, 'pagination setup did not create a status lead');

    await runExpectedSseNavigationPhase(
      sseMonitor,
      `${new URL(page.url()).pathname || '<initial>'} -> /leads pagination`,
      async () => {
        await page.goto(`${frontendBaseUrl}/leads`, { waitUntil: 'domcontentloaded' });
        await waitForBodyText(page, '1-100 of 113');
        await waitForBodyText(page, statusLead.name);
        await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
      }
    );
    await page.getByText(statusLead.name, { exact: true }).click();
    await waitForBodyText(page, `Lead Details: ${statusLead.name}`);
    await page.locator('select').last().selectOption('qualified');
    await waitForLeadStatus(api, statusLead.id, 'qualified');
    await page.waitForFunction(
      () => Array.from(document.querySelectorAll('select')).some((select) => select.value === 'qualified'),
      null,
      { timeout: 10_000 }
    );

    await page.getByRole('button', { name: 'Next' }).click();
    await waitForBodyText(page, '101-113 of 113');
    await waitForBodyText(page, 'Marina Costa');

    await page.getByRole('button', { name: 'Previous' }).click();
    await waitForBodyText(page, '1-100 of 113');
    await waitForBodyText(page, statusLead.name);

    completedChecks.push('LeadsQueue real API pagination, next/previous, and fresh selected status');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/leads',
      expectedText: ['1-100 of 113', '101-113 of 113', 'Marina Costa'],
      page,
      error,
    }));
  }
}

async function checkDashboardActivity(productDefects, completedChecks, page, api, apiRaw) {
  try {
    const totals = [];
    for (const range of ['7d', '30d', '24h']) {
      // The initial 24h response is still fresh in React Query's cache. New
      // ranges must request data; revisiting 24h may correctly reuse its cache.
      const responsePromise = range === '24h' ? null : page.waitForResponse((response) => {
        const url = new URL(response.url());
        return url.pathname === '/api/v1/dashboard/call-volume'
          && url.searchParams.get('range') === range
          && url.searchParams.get('establishment_id') === DEMO_ESTABLISHMENT_ID;
      }, { timeout: 10_000 });
      await page.getByRole('button', { name: range, exact: true }).click();
      const expected = await api(`/dashboard/call-volume?establishment_id=${DEMO_ESTABLISHMENT_ID}&range=${range}`);
      const response = responsePromise ? await responsePromise : null;
      if (response) assert.equal(response.status(), 200);
      const points = response ? await response.json() : expected;
      assert.equal(points.length, range === '24h' ? 24 : Number.parseInt(range));
      assert.deepEqual(points, expected);
      const total = points.reduce((sum, point) => sum + point.value, 0);
      totals.push(total);
      const bucketUnit = range === '24h' ? 'hour' : 'day';
      await page.getByRole('img', {
        name: `Call volume: ${total} calls in ${points.length} UTC ${bucketUnit} buckets`, exact: true,
      }).waitFor({ state: 'visible' });
      assert.ok(await page.locator('.dashboard-chart .recharts-line-curve').getAttribute('d'));
    }
    assert.ok(totals[1] > totals[0], '30d must include fixture calls outside the 7d window');
    assert.ok(totals[0] > totals[2], '7d must include fixture calls outside the 24h window');
    const denied = await apiRaw('/dashboard/call-volume?establishment_id=not_a_member&range=24h');
    assert.equal(denied.status, 403);
    completedChecks.push('dashboard range buttons request distinct tenant-scoped aggregates and render the returned counts');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/dashboard activity data',
      page,
      error,
      extra: {
        pendingApiRequests: summarizePendingApiRequests(page.pendingApiRequestsForSmoke),
        sseActivePhase: page.sseMonitorForSmoke?.activePhase ?? null,
      },
    }));
  }
}

function summarizePendingApiRequests(pendingApiRequests) {
  if (!pendingApiRequests) return [];
  return [...pendingApiRequests].map((request) => ({
    method: request.method(),
    path: sanitizePath(request.url()),
    resourceType: request.resourceType(),
  }));
}

async function checkReportHeadlineTotals(productDefects, completedChecks, page, api) {
  try {
    const calls = await api(`/calls?establishment_id=${DEMO_ESTABLISHMENT_ID}&limit=100`);
    assert.ok(calls.items.length > 0, 'headline regression requires nonempty data');
    for (const days of [30, 7, 90]) {
      if (days !== 30) {
        const responsePromise = page.waitForResponse((response) => {
          const url = new URL(response.url());
          return url.pathname === '/api/v1/reports/operational'
            && url.searchParams.get('days') === String(days);
        });
        await page.getByRole('button', { name: `Last ${days} days`, exact: true }).click();
        assert.equal((await responsePromise).status(), 200);
      }
      const report = await api(`/reports/operational?establishment_id=${DEMO_ESTABLISHMENT_ID}&days=${days}`);
      // SQLite drops timezone offsets from the known UTC demo fixture. Do not
      // interpret those stored timestamps using the test runner's local zone.
      const inPeriod = calls.items.filter((call) => {
        const timestamp = /(?:Z|[+-]\d{2}:\d{2})$/.test(call.started_at)
          ? call.started_at : `${call.started_at}Z`;
        return Date.parse(timestamp) >= Date.parse(report.period_start)
          && Date.parse(timestamp) <= Date.parse(report.period_end);
      });
      const expected = {
        total_calls: inPeriod.length,
        completed_calls: inPeriod.filter((call) => call.status === 'completed').length,
        failed_calls: inPeriod.filter((call) => call.status === 'failed').length,
      };
      assert.ok(expected.total_calls > 0);
      const labels = { total_calls: 'Total calls', completed_calls: 'Completed calls', failed_calls: 'Failed calls' };
      for (const [field, value] of Object.entries(expected)) {
        assert.equal(report[field], value, `report ${field} must match persisted calls`);
        const card = page.locator('.grid-3 .card').filter({ has: page.getByText(labels[field], { exact: true }) });
        await card.locator('h3').filter({ hasText: new RegExp(`^${value}$`) }).waitFor({ state: 'visible' });
      }
    }
    completedChecks.push('analytics headlines equal nonempty persisted call totals across 7d/30d/90d ranges');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/reports/analytics headline totals',
      page,
      error,
      includeBody: false,
    }));
  }
}

async function checkReportCsvDownload(productDefects, completedChecks, page, apiRaw, sseMonitor, frontendBaseUrl) {
  try {
    await runExpectedSseNavigationPhase(
      sseMonitor,
      `${new URL(page.url()).pathname || '<initial>'} -> /reports/export`,
      async () => {
        await page.goto(`${frontendBaseUrl}/reports/export`, { waitUntil: 'domcontentloaded' });
        await waitForBodyText(page, 'CSV export');
        await waitForPendingApiRequests(page.pendingApiRequestsForSmoke);
      }
    );
    await page.locator('#report-days').fill('90');
    await page.locator('#report-limit').fill('10');

    const csvResponsePromise = page.waitForResponse(
      (response) =>
        response.url().includes('/api/v1/reports/calls.csv') &&
        response.request().method() === 'GET' &&
        response.status() === 200,
      { timeout: 10_000 }
    );
    const downloadPromise = page.waitForEvent('download', { timeout: 10_000 });
    await page.getByRole('button', { name: /Download calls CSV/i }).click();
    const [csvResponse, download] = await Promise.all([csvResponsePromise, downloadPromise]);
    assert.match(
      csvResponse.headers()['content-type'] ?? '',
      /text\/csv/,
      'reports CSV response did not use a text/csv content type'
    );
    assert.match(download.suggestedFilename(), /^calls-demo_est_aur-90d\.csv$/);
    const stream = await download.createReadStream();
    assert.ok(stream, 'Playwright did not expose a readable CSV download stream');
    const csv = await readStreamText(stream);
    assert.match(csv, /^id,started_at,direction,provider,channel,status,campaign_id,lead_id,duration_seconds,sentiment_label/m);
    assert.ok(csv.includes(DEMO_CALL_ID), `downloaded calls CSV did not include ${DEMO_CALL_ID}:\n${csv}`);

    const tenantDenied = await apiRaw(
      '/reports/calls.csv?establishment_id=not_a_member&days=90&limit=10'
    );
    assert.equal(tenantDenied.status, 403, `cross-tenant CSV request returned ${tenantDenied.status}`);

    completedChecks.push('reports CSV download returns fixture rows and rejects cross-tenant export');
  } catch (error) {
    productDefects.push(await makeProductDefect({
      route: '/reports/export',
      expectedText: ['CSV export', DEMO_CALL_ID, 'cross-tenant CSV request returned 403'],
      page,
      error,
    }));
  }
}

async function waitForImportedLead(api) {
  const started = Date.now();
  while (Date.now() - started < 10_000) {
    const leads = await api(
      `/leads?establishment_id=${DEMO_ESTABLISHMENT_ID}&source=browser_smoke&limit=10`
    );
    const imported = leads.items?.find((lead) => lead.name === IMPORTED_LEAD_NAME);
    if (imported) return imported;
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }
  throw new Error('imported lead was not found through /api/v1/leads');
}

async function waitForApiKeyStatus(api, apiKeyId, expectedStatus) {
  const started = Date.now();
  while (Date.now() - started < 10_000) {
    const keys = await api(`/api-keys?establishment_id=${DEMO_ESTABLISHMENT_ID}`);
    const key = keys.find((item) => item.id === apiKeyId);
    if (key?.status === expectedStatus) return key;
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }
  throw new Error(`API key ${apiKeyId} did not reach status ${expectedStatus}`);
}

function assertApiKeySecretResponse(key, { expectedName }) {
  assert.equal(key.name, expectedName);
  assert.match(key.key, /^ocp_/, 'created API key secret did not use ocp_ prefix');
  assert.equal(key.secret, key.key, 'created API key response key and secret fields diverged');
  assert.equal(key.key_prefix, key.key.slice(0, 12), 'created API key prefix did not match secret prefix');
  assert.equal(key.status, 'active');
  assert.equal(key.is_active, true);
  assert.deepEqual([...key.scopes].sort(), ['calls', 'reports']);
}

async function assertApiKeyListMetadata(api, apiKeyId, expectations) {
  const keys = await api(`/api-keys?establishment_id=${DEMO_ESTABLISHMENT_ID}`);
  const key = keys.find((item) => item.id === apiKeyId);
  assert.ok(key, `API key ${apiKeyId} missing from list response`);
  assert.equal(key.name, expectations.expectedName);
  assert.equal(key.key_prefix, expectations.expectedPrefix);
  assert.equal(key.prefix, expectations.expectedPrefix);
  assert.equal(key.status, expectations.expectedStatus);
  assert.equal(key.is_active, expectations.expectedActive);
  assert.equal(key.rate_limit_per_minute, expectations.expectedRateLimit);
  assert.equal(key.rate_limit, expectations.expectedRateLimit);
  assert.equal(Object.hasOwn(key, 'key'), false, 'list response leaked one-time API key secret as key');
  assert.equal(Object.hasOwn(key, 'secret'), false, 'list response leaked one-time API key secret as secret');
  return key;
}

async function assertExternalApiKeyCanReadCalls(apiRaw, secret) {
  const response = await apiRaw('/external/calls?limit=5', {
    skipBearer: true,
    headers: { 'X-API-Key': secret },
  });
  assert.equal(response.status, 200, `external calls API rejected a usable API key: ${response.text}`);
  assert.ok(
    response.body?.items?.some((call) => call.call_id === DEMO_CALL_ID),
    `external calls API did not return fixture call ${DEMO_CALL_ID}`
  );
}

async function assertExternalApiKeyRejected(apiRaw, secret, { status, code, label }) {
  const response = await apiRaw('/external/calls?limit=5', {
    skipBearer: true,
    headers: { 'X-API-Key': secret },
  });
  assert.equal(response.status, status, `${label} returned HTTP ${response.status}: ${response.text}`);
  assert.equal(response.body?.detail?.code, code, `${label} returned unexpected error body: ${response.text}`);
}

async function waitForLeadStatus(api, leadId, status) {
  const started = Date.now();
  while (Date.now() - started < 10_000) {
    const leads = await api(
      `/leads?establishment_id=${DEMO_ESTABLISHMENT_ID}&source=pagination_smoke&limit=100`
    );
    const lead = leads.items?.find((item) => item.id === leadId);
    if (lead?.status === status) return;
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 250));
  }
  throw new Error(`lead ${leadId} did not reach status ${status}`);
}

function csvCell(value) {
  return /[",\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
}

async function waitForBodyText(page, text, timeout = 10_000) {
  await page.waitForFunction(
    (expected) => document.body?.innerText?.includes(expected),
    text,
    { timeout }
  );
}

async function waitForPath(page, pathname, timeout = 15_000) {
  await page.waitForFunction(
    (expectedPath) => window.location.pathname === expectedPath,
    pathname,
    { timeout }
  );
}

async function getBodyText(page) {
  return page
    .evaluate(() => document.body?.innerText ?? '')
    .then((text) => text.slice(0, 2_000))
    .catch((error) => `<unable to read body: ${error.message}>`);
}

async function getDiagnosticBodyText(page) {
  return redactDiagnosticText(await getBodyText(page));
}

async function makeProductDefect({
  route,
  expectedText,
  page,
  error,
  includeBody = true,
  extra = {},
}) {
  const defect = {
    route,
    ...extra,
    ...makeDiagnosticErrorFields(error),
  };
  if (expectedText !== undefined) {
    defect.expectedText = expectedText;
  }
  if (page) {
    defect.currentPath = sanitizePath(page.url());
    if (includeBody) {
      defect.body = await getDiagnosticBodyText(page);
    }
  }
  return defect;
}

function makeDiagnosticErrorFields(error) {
  return {
    message: redactDiagnosticText(error?.message ?? String(error)),
    stack: error?.stack ? redactDiagnosticText(error.stack) : undefined,
    cause: error?.cause ? redactDiagnosticText(error.cause?.message ?? String(error.cause)) : undefined,
  };
}

async function stopProcess(childProcess) {
  if (childProcess.exitCode !== null || childProcess.signalCode !== null) return;
  childProcess.kill('SIGTERM');
  await Promise.race([
    new Promise((resolvePromise) => childProcess.once('exit', resolvePromise)),
    new Promise((resolvePromise) => setTimeout(resolvePromise, 5_000)).then(() => {
      if (childProcess.exitCode === null && childProcess.signalCode === null) {
        childProcess.kill('SIGKILL');
      }
    }),
  ]);
}

async function closeFrontendServer(server) {
  await new Promise((resolvePromise, reject) => {
    server.httpServer.close((error) => {
      if (error) {
        reject(error);
        return;
      }
      resolvePromise();
    });
  }).catch(() => {});
}
