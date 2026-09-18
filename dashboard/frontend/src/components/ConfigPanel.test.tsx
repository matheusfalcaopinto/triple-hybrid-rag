import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ConfigItem } from "../hooks/useApi";
import { ConfigPanel } from "./ConfigPanel";

const tenantState = { tenantId: "tenant-a" };

vi.mock("../context/useTenant", () => ({
  useTenant: () => ({ tenantId: tenantState.tenantId, isReady: true }),
}));

function configItem(overrides: Partial<ConfigItem> = {}): ConfigItem {
  return {
    value: 5,
    category: "Top-K Settings",
    type: "integer",
    description: "Final Top K",
    min: 1,
    max: 20,
    mutable: true,
    ...overrides,
  };
}

function configResponse(
  options: {
    finalTopK?: number;
    includeAudit?: boolean;
    truncatedAudit?: boolean;
    immutable?: boolean;
  } = {},
) {
  const key = "rag_final_top_k";
  const response: {
    config: Record<string, ConfigItem>;
    categories: string[];
    audit_history?: Array<Record<string, unknown>>;
  } = {
    config: {
      [key]: configItem({ value: options.finalTopK ?? 5 }),
      rag_startup_profile: configItem({
        value: "local",
        category: "Provider Selection",
        type: "string",
        description: "Startup profile",
        mutable: options.immutable ? false : true,
      }),
    },
    categories: ["Top-K Settings", "Provider Selection"],
  };
  if (options.includeAudit) {
    response.audit_history = options.truncatedAudit
      ? [
          {
            id: "unrelated",
            tenant_id: tenantState.tenantId,
            config_key: "rag_unrelated_setting",
            old_value: "a",
            new_value: "b",
            actor: "dashboard-admin",
            set_at: "2026-09-12T12:00:00Z",
            action: "runtime_config_update",
          },
        ]
      : [];
  }
  return response;
}

function jsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { "Content-Type": "application/json", ...(init.headers ?? {}) },
  });
}

function deferredResponse() {
  let resolve!: (value: Response) => void;
  const promise = new Promise<Response>((innerResolve) => {
    resolve = innerResolve;
  });
  return { promise, resolve };
}

function requestTenant(call: unknown): string | null {
  const [, init] = call as [string, RequestInit | undefined];
  return new Headers(init?.headers).get("X-Tenant-ID");
}

function requestBody(call: unknown): Record<string, unknown> {
  const [, init] = call as [string, RequestInit | undefined];
  return JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
}

function configCalls() {
  return vi
    .mocked(globalThis.fetch)
    .mock.calls.filter(([url]) => String(url).endsWith("/config"));
}

function resetCalls() {
  return vi
    .mocked(globalThis.fetch)
    .mock.calls.filter(
      ([url, init]) =>
        String(url).endsWith("/config/reset") && init?.method === "POST",
    );
}

beforeEach(() => {
  tenantState.tenantId = "tenant-a";
  vi.spyOn(globalThis, "fetch");
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ConfigPanel default reset controls", () => {
  it("shows reset controls for mutable settings without audit history", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock.mockResolvedValueOnce(jsonResponse(configResponse()));

    render(<ConfigPanel />);

    expect(
      await screen.findByRole("button", { name: /reset setting to defaults/i }),
    ).toBeTruthy();
    expect(
      screen.getByRole("button", { name: /reset category to defaults/i }),
    ).toBeTruthy();
  });

  it("keeps reset controls available when audit history is truncated", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        configResponse({ includeAudit: true, truncatedAudit: true }),
      ),
    );

    render(<ConfigPanel />);

    expect(
      await screen.findByRole("button", { name: /reset setting to defaults/i }),
    ).toBeTruthy();
  });

  it("resets selected mutable keys for the active tenant and reloads defaults", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 6 })))
      .mockResolvedValueOnce(jsonResponse({ status: "reset" }))
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 5 })));

    render(<ConfigPanel />);

    fireEvent.click(
      await screen.findByRole("button", { name: /reset setting to defaults/i }),
    );

    await waitFor(() =>
      expect(
        screen.getByText(/configuration overrides reset successfully/i),
      ).toBeTruthy(),
    );
    expect(resetCalls()).toHaveLength(1);
    expect(requestTenant(resetCalls()[0])).toBe("tenant-a");
    expect(requestBody(resetCalls()[0]).keys).toEqual(["rag_final_top_k"]);
    expect(screen.getByRole("spinbutton")).toHaveProperty("value", "5");
    expect(
      screen.getByRole("button", { name: /reset setting to defaults/i }),
    ).toBeTruthy();
  });

  it("saves an edited value, reloads, then resets it through the visible setting control", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 5 })))
      .mockResolvedValueOnce(jsonResponse({ status: "updated" }))
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 8 })))
      .mockResolvedValueOnce(jsonResponse({ status: "reset" }))
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 5 })));

    render(<ConfigPanel />);

    const numberInput = await screen.findByRole("spinbutton");
    fireEvent.change(numberInput, { target: { value: "8" } });
    fireEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(
        screen.getByText(/configuration saved successfully/i),
      ).toBeTruthy(),
    );
    expect(
      requestBody(vi.mocked(globalThis.fetch).mock.calls[1]).updates,
    ).toEqual({
      rag_final_top_k: 8,
    });

    fireEvent.click(
      screen.getByRole("button", { name: /reset setting to defaults/i }),
    );

    await waitFor(() =>
      expect(
        screen.getByText(/configuration overrides reset successfully/i),
      ).toBeTruthy(),
    );
    expect(resetCalls()).toHaveLength(1);
    expect(requestBody(resetCalls()[0]).keys).toEqual(["rag_final_top_k"]);
    expect(screen.getByRole("spinbutton")).toHaveProperty("value", "5");
  });

  it("reports reset failures without clearing reset controls", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 6 })))
      .mockResolvedValueOnce(
        jsonResponse({ detail: "backend unavailable" }, { status: 503 }),
      );

    render(<ConfigPanel />);

    fireEvent.click(
      await screen.findByRole("button", { name: /reset setting to defaults/i }),
    );

    expect(await screen.findByText(/backend unavailable/i)).toBeTruthy();
    expect(
      screen.getByRole("button", { name: /reset setting to defaults/i }),
    ).toBeTruthy();
  });

  it("disables immutable startup fields and excludes them from reset controls", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        config: {
          rag_startup_profile: configItem({
            value: "local",
            category: "Provider Selection",
            type: "string",
            description: "Startup profile",
            mutable: false,
          }),
        },
        categories: ["Provider Selection"],
        audit_history: [
          {
            id: "startup",
            tenant_id: "tenant-a",
            config_key: "rag_startup_profile",
            old_value: "remote",
            new_value: "local",
            actor: "dashboard-admin",
            set_at: "2026-09-12T12:00:00Z",
            action: "runtime_config_update",
          },
        ],
      }),
    );

    render(<ConfigPanel />);

    const input = await screen.findByDisplayValue("local");
    expect((input as HTMLInputElement).disabled).toBe(true);
    expect(screen.getByText("Read-only")).toBeTruthy();
    expect(
      screen.queryByRole("button", { name: /reset setting to defaults/i }),
    ).toBeNull();
    expect(
      screen.queryByRole("button", { name: /reset category to defaults/i }),
    ).toBeNull();
  });

  it("does not display a stale reset failure after switching tenants", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    const resetA = deferredResponse();
    fetchMock
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 6 })))
      .mockReturnValueOnce(resetA.promise)
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 5 })));

    const { rerender } = render(<ConfigPanel />);

    fireEvent.click(
      await screen.findByRole("button", { name: /reset setting to defaults/i }),
    );
    tenantState.tenantId = "tenant-b";
    rerender(<ConfigPanel />);

    await act(async () => {
      resetA.resolve(
        jsonResponse({ detail: "backend unavailable" }, { status: 503 }),
      );
    });

    await waitFor(() =>
      expect(screen.getByRole("spinbutton")).toHaveProperty("value", "5"),
    );
    expect(screen.queryByText(/backend unavailable/i)).toBeNull();
    expect(
      screen.queryByText(/failed to reset configuration overrides/i),
    ).toBeNull();
    expect(resetCalls()).toHaveLength(1);
    expect(requestTenant(resetCalls()[0])).toBe("tenant-a");
  });

  it("clears pending changes and ignores stale config loads after a tenant switch", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    const tenantAConfig = deferredResponse();
    fetchMock
      .mockReturnValueOnce(tenantAConfig.promise)
      .mockResolvedValueOnce(jsonResponse(configResponse({ finalTopK: 5 })));

    const { rerender } = render(<ConfigPanel />);
    await waitFor(() => expect(configCalls()).toHaveLength(1));
    tenantState.tenantId = "tenant-b";
    rerender(<ConfigPanel />);

    await act(async () => {
      tenantAConfig.resolve(jsonResponse(configResponse({ finalTopK: 9 })));
    });

    await waitFor(() =>
      expect(screen.getByRole("spinbutton")).toHaveProperty("value", "5"),
    );
    expect(screen.queryByRole("button", { name: /save changes/i })).toBeNull();
    expect(configCalls()).toHaveLength(2);
    expect(requestTenant(configCalls()[0])).toBe("tenant-a");
    expect(requestTenant(configCalls()[1])).toBe("tenant-b");
  });

  it("binds entity extraction to a profile UUID and checks extraction readiness without activation", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock
      .mockResolvedValueOnce(
        jsonResponse({
          config: {
            rag_entity_extraction_profile_id: configItem({
              value: null,
              category: "Entity Extraction",
              type: "string",
              description: "Entity extraction profile",
              mutable: true,
              source: "installation",
            } as Partial<ConfigItem>),
            rag_graph_promotion_policy: configItem({
              value: "manual_single_source_v1",
              category: "Entity Extraction",
              type: "string",
              description: "Graph promotion policy",
              mutable: true,
              source: "tenant_override",
              options: [
                { value: "corroborated_v1", label: "Corroborated" },
                {
                  value: "manual_single_source_v1",
                  label: "Manual single source",
                },
              ],
            } as Partial<ConfigItem>),
          },
          categories: ["Entity Extraction"],
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          profiles: [
            {
              id: "profile-qwen",
              tenant_id: "tenant-a",
              provider_type: "openai_compatible",
              provider_kind: "llm",
              display_name: "Qwen extractor",
              base_url: "http://127.0.0.1:8000",
              model: "Qwen3-8B-GGUF",
              config: {},
              has_api_key: false,
              secret_updated_at: null,
              is_active: false,
              readiness_status: "unknown",
              readiness_checked_at: null,
              created_at: "2026-09-15T00:00:00Z",
              updated_at: "2026-09-15T00:00:00Z",
            },
          ],
          catalog: {},
          warnings: [],
          active_profile_id: null,
          tenant_id: "tenant-a",
          api_version: "v1",
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          readiness_status: "ready",
          readiness_payload: { entity_extraction: { status: "ready" } },
        }),
      )
      .mockResolvedValueOnce(jsonResponse({ status: "updated" }))
      .mockResolvedValueOnce(
        jsonResponse({
          config: {
            rag_entity_extraction_profile_id: configItem({
              value: "profile-qwen",
              category: "Entity Extraction",
              type: "string",
              description: "Entity extraction profile",
              mutable: true,
              source: "tenant_override",
            } as Partial<ConfigItem>),
          },
          categories: ["Entity Extraction"],
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({ profiles: [], catalog: {}, warnings: [] }),
      );

    render(<ConfigPanel />);

    const select = await screen.findByTestId(
      "config-select-rag_entity_extraction_profile_id",
    );
    await waitFor(() =>
      expect(screen.getByText("Source: installation")).toBeTruthy(),
    );
    await waitFor(() =>
      expect(screen.getByText(/Qwen extractor/i)).toBeTruthy(),
    );
    fireEvent.change(select, { target: { value: "profile-qwen" } });
    expect(screen.getByText(/Selected model: Qwen3-8B-GGUF/i)).toBeTruthy();
    fireEvent.click(
      screen.getByRole("button", { name: /check extraction readiness/i }),
    );

    await waitFor(() =>
      expect(screen.getByText(/extraction readiness: ready/i)).toBeTruthy(),
    );
    fireEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(
        screen.getByText(/configuration saved successfully/i),
      ).toBeTruthy(),
    );
    const readinessCall = fetchMock.mock.calls.find(
      ([url, init]) =>
        String(url).endsWith(
          "/v1/llm-profiles/profile-qwen/extraction-readiness",
        ) && init?.method === "POST",
    );
    expect(readinessCall).toBeTruthy();
    expect(requestTenant(readinessCall)).toBe("tenant-a");
    expect(
      fetchMock.mock.calls.some(([url]) => String(url).includes("/activate")),
    ).toBe(false);
    const updateCall = configCalls().find(
      ([, init]) => init?.method === "POST",
    );
    expect(requestBody(updateCall).updates).toMatchObject({
      rag_entity_extraction_profile_id: "profile-qwen",
    });
  });
});
