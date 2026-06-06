/// <reference types="vitest" />
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'fs'
import path from 'path'

// Check if SSL certificates exist
const certsDir = path.resolve(__dirname, '../certs')
const keyPath = path.join(certsDir, 'key.pem')
const certPath = path.join(certsDir, 'cert.pem')

const httpsConfig = fs.existsSync(keyPath) && fs.existsSync(certPath)
  ? {
      key: fs.readFileSync(keyPath),
      cert: fs.readFileSync(certPath),
    }
  : undefined

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Bind to all interfaces for network access
    host: '0.0.0.0',
    port: 5173,
    // Enable HTTPS if certificates are available
    https: httpsConfig,
    // Proxy API requests to backend (HTTPS)
    proxy: {
      '/api': {
        target: 'https://localhost:8009',
        changeOrigin: true,
        secure: false, // Accept self-signed certificates
        ws: true,
        configure: (proxy: { on: (event: string, cb: (err: Error) => void) => void }) => {
          proxy.on('error', (err: Error) => {
            console.log('Proxy error:', err);
          });
        },
      },
      '/v1': {
        target: 'https://localhost:8009',
        changeOrigin: true,
        secure: false,
        ws: true,
      },
    },
  },
  preview: {
    host: '0.0.0.0',
    port: 5173,
    https: httpsConfig,
  },
  // Cast through unknown to attach vitest's `test` config to vite's UserConfig.
  // The triple-slash reference above provides the type augmentation; vite's
  // defineConfig generic doesn't expose the merged type at the call site, so
  // we widen explicitly here. This avoids a duplicate-vite import that
  // vitest 2.1.9's bundled vite types would otherwise cause.
  test: {
    environment: 'jsdom',
    globals: false,
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
    // `*.contract.test.ts` files are fixture/data libraries, not real tests.
    // They are excluded from vitest discovery so they don't show up as
    // "no test suite found" failures. They remain importable as fixtures.
    exclude: ['node_modules', 'dist', 'e2e', '**/*.contract.test.ts'],
  },
} as unknown as Parameters<typeof defineConfig>[0] & {
  test: {
    environment: 'jsdom';
    globals: boolean;
    include: string[];
    exclude: string[];
  };
})
