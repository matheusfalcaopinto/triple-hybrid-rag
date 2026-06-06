import { defineConfig, devices } from '@playwright/test';

// Set THR_E2E_SKIP_WEBSERVER=1 to skip the webServer step (useful when a dev
// server is already running, e.g. when iterating locally). Default behaviour
// starts `npm run dev` automatically.

const useExistingServer = process.env.THR_E2E_SKIP_WEBSERVER === '1';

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
        baseURL: 'https://localhost:5173',
        ignoreHTTPSErrors: true,
        trace: 'on-first-retry',
    },
    projects: [
        {
            name: 'chromium',
            use: { ...devices['Desktop Chrome'] },
        },
    ],
    webServer: useExistingServer
        ? undefined
        : {
              command: 'npm run dev',
              url: 'https://localhost:5173',
              reuseExistingServer: !process.env.CI,
              timeout: 60_000,
              ignoreHTTPSErrors: true,
          },
    ignoreHTTPSErrors: true,
});
