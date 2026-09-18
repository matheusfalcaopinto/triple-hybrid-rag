import { X509Certificate } from "node:crypto";
import fs from "node:fs";
import https from "node:https";
import path from "node:path";

export type DashboardProxyTlsOptions = {
  secure: boolean;
  agent?: https.Agent;
};

type EnvLike = Record<string, string | undefined>;

function parseProxyTarget(target: string): URL {
  try {
    return new URL(target);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`Dashboard proxy target is not a valid URL: ${message}`);
  }
}

function validateCertificateBundle(ca: Buffer, caPath: string): void {
  const certificates = ca
    .toString("utf8")
    .match(/-----BEGIN CERTIFICATE-----[\s\S]+?-----END CERTIFICATE-----/g);
  if (!certificates?.length) {
    throw new Error(
      `THR_DASHBOARD_PROXY_CA_FILE is not a valid CA bundle: ${caPath}: no certificates found`,
    );
  }

  for (const certificate of certificates) {
    try {
      new X509Certificate(certificate);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new Error(
        `THR_DASHBOARD_PROXY_CA_FILE is not a valid CA bundle: ${caPath}: ${message}`,
      );
    }
  }
}

export function buildDashboardProxyTlsOptions(
  env: EnvLike,
  target: string,
  cwd = process.cwd(),
): DashboardProxyTlsOptions {
  const rawCaFile = env.THR_DASHBOARD_PROXY_CA_FILE?.trim();
  if (!rawCaFile) {
    return { secure: false };
  }

  const targetUrl = parseProxyTarget(target);
  if (targetUrl.protocol !== "https:") {
    throw new Error(
      "THR_DASHBOARD_PROXY_CA_FILE requires an https dashboard proxy target",
    );
  }

  const caPath = path.resolve(cwd, rawCaFile);
  let ca: Buffer;
  try {
    ca = fs.readFileSync(caPath);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(
      `THR_DASHBOARD_PROXY_CA_FILE is not readable: ${caPath}: ${message}`,
    );
  }

  if (ca.length === 0) {
    throw new Error(`THR_DASHBOARD_PROXY_CA_FILE is empty: ${caPath}`);
  }

  validateCertificateBundle(ca, caPath);

  return {
    secure: true,
    agent: new https.Agent({ ca }),
  };
}
