/// <reference types="vitest" />
import type { IncomingMessage } from "node:http";
import { defineConfig, loadEnv } from "vite";
import type { UserConfig } from "vite";
import react from "@vitejs/plugin-react";
import fs from "fs";
import path from "path";
import { stripHopByHopResponseHeaders } from "./proxyHeaders";
import { buildDashboardProxyTlsOptions } from "./proxyTls";

// Check if SSL certificates exist
const certsDir = path.resolve(__dirname, "../certs");
const keyPath = path.join(certsDir, "key.pem");
const certPath = path.join(certsDir, "cert.pem");
const hasHttpsCertificates = fs.existsSync(keyPath) && fs.existsSync(certPath);

const httpsConfig = hasHttpsCertificates
  ? {
      key: fs.readFileSync(keyPath),
      cert: fs.readFileSync(certPath),
    }
  : undefined;

type ProxyLike = {
  on(event: "proxyRes", listener: (proxyRes: IncomingMessage) => void): void;
  on(event: "error", listener: (err: Error) => void): void;
};

function configureDashboardProxy(proxy: ProxyLike): void {
  proxy.on("proxyRes", stripHopByHopResponseHeaders);
  proxy.on("error", (err) => {
    console.log("Proxy error:", err);
  });
}

function cleanProxyTarget(target: string): string {
  return target.trim().replace(/\/+$/, "");
}

type ViteConfigWithTest = UserConfig & {
  test: {
    environment: "jsdom";
    globals: boolean;
    include: string[];
    exclude: string[];
  };
};

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const proxyTarget = cleanProxyTarget(
    env.THR_DASHBOARD_API_URL ||
      env.VITE_API_TARGET ||
      `${hasHttpsCertificates ? "https" : "http"}://localhost:8009`,
  );
  const proxyTimeoutMs = Number(env.THR_DASHBOARD_PROXY_TIMEOUT_MS || 370_000);
  const proxyTlsOptions = buildDashboardProxyTlsOptions(env, proxyTarget);

  const config: ViteConfigWithTest = {
    plugins: [react()],
    server: {
      // Bind to all interfaces for network access
      host: "0.0.0.0",
      port: 5173,
      // Enable HTTPS if certificates are available
      https: httpsConfig,
      proxy: {
        "/api": {
          target: proxyTarget,
          changeOrigin: true,
          ...proxyTlsOptions,
          ws: true,
          timeout: proxyTimeoutMs,
          proxyTimeout: proxyTimeoutMs,
          configure: configureDashboardProxy,
        },
        "/v1": {
          target: proxyTarget,
          changeOrigin: true,
          ...proxyTlsOptions,
          ws: true,
          timeout: proxyTimeoutMs,
          proxyTimeout: proxyTimeoutMs,
          configure: configureDashboardProxy,
        },
        "/htmx": {
          target: proxyTarget,
          changeOrigin: true,
          ...proxyTlsOptions,
          timeout: proxyTimeoutMs,
          proxyTimeout: proxyTimeoutMs,
          configure: configureDashboardProxy,
        },
      },
    },
    preview: {
      host: "0.0.0.0",
      port: 5173,
      https: httpsConfig,
    },
    // Cast through unknown to attach vitest's `test` config to vite's UserConfig.
    // The triple-slash reference above provides the type augmentation; vite's
    // defineConfig generic doesn't expose the merged type at the call site, so
    // we widen explicitly here. This avoids a duplicate-vite import that
    // vitest 2.1.9's bundled vite types would otherwise cause.
    test: {
      environment: "jsdom",
      globals: false,
      include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
      // `*.contract.test.ts` files are fixture/data libraries, not real tests.
      // They are excluded from vitest discovery so they don't show up as
      // "no test suite found" failures. They remain importable as fixtures.
      exclude: ["node_modules", "dist", "e2e", "**/*.contract.test.ts"],
    },
  };

  return config;
});
