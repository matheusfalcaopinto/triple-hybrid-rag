import { defineConfig, devices } from '@playwright/test';

// Set THR_E2E_SKIP_WEBSERVER=1 to skip the webServer step (useful when a dev
// server is already running, e.g. when iterating locally). Default behaviour
// starts `npm run dev` automatically.

const useExistingServer = process.env.THR_E2E_SKIP_WEBSERVER === '1';
const chromiumExecutable = process.env.THR_E2E_CHROMIUM_EXECUTABLE;
const baseURL = process.env.THR_E2E_BASE_URL ?? 'https://localhost:5173';

export default defineConfig({
    testDir: './e2e',
    fullyParallel: true,
    forbidOnly: !!process.env.CI,
    retries: process.env.CI ? 2 : 0,
    workers: process.env.CI ? 1 : undefined,
    reporter: process.env.CI ? 'list' : 'list',
    timeout: 30_000,
    expect: { timeout: 5_000 },
    use: {
        // The dashboard dev server serves HTTPS when certs are present.
        // We disable verification because the certs are self-signed.
        baseURL,
        ignoreHTTPSErrors: true,
        trace: 'on-first-retry',
    },
    projects: [
        {
            name: 'chromium',
            use: {
                ...devices['Desktop Chrome'],
                launchOptions: chromiumExecutable
                    ? { executablePath: chromiumExecutable, args: ['--no-sandbox'] }
                    : undefined,
            },
        },
    ],
    webServer: useExistingServer
        ? undefined
        : {
              command: 'npm run dev',
              url: baseURL,
              reuseExistingServer: !process.env.CI,
              timeout: 60_000,
              ignoreHTTPSErrors: true,
          },
    ignoreHTTPSErrors: true,
});
