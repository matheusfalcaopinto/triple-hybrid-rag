import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { useEffect } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ConfigItem } from "../hooks/useApi";
import { useConfig } from "../hooks/useApi";
import { ConfigPanel } from "./ConfigPanel";

const tenantState = { tenantId: "tenant-a" };

vi.mock("../context/useTenant", () => ({
  useTenant: () => ({ tenantId: tenantState.tenantId, isReady: true }),
}));

function item(key: "final" | "parent", value: number): ConfigItem {
  return {
    value,
    category: "Top-K Settings",
    type: "integer",
    description: key === "final" ? "Final Top K" : "Parent Top K",
    min: 1,
    max: 20,
    mutable: true,
  };
}

function twoSettingConfig(finalTopK: number, parentTopK: number) {
  return {
    config: {
      rag_final_top_k: item("final", finalTopK),
      rag_parent_top_k: item("parent", parentTopK),
    },
    categories: ["Top-K Settings"],
  };
}

function jsonResponse(body: unknown, init: ResponseInit = {}) {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { "Content-Type": "application/json", ...(init.headers ?? {}) },
  });
}

function requestTenant(call: unknown): string | null {
  const [, init] = call as [string, RequestInit | undefined];
  return new Headers(init?.headers).get("X-Tenant-ID");
}

function requestBody(call: unknown): Record<string, unknown> {
  const [, init] = call as [string, RequestInit | undefined];
  return JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
}

function hasText(text: string) {
  return (_content: string, element: Element | null) =>
    element?.textContent?.replace(/\s+/g, " ").trim() === text;
}

function FetchOnConfigCallback() {
  const { getConfig } = useConfig();
  useEffect(() => {
    void getConfig();
  }, [getConfig]);
  return null;
}

beforeEach(() => {
  tenantState.tenantId = "tenant-a";
  vi.spyOn(globalThis, "fetch");
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ConfigPanel tenant and reset integration", () => {
  it("resetting one field preserves another unsaved field", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock
      .mockResolvedValueOnce(jsonResponse(twoSettingConfig(5, 6)))
      .mockResolvedValueOnce(jsonResponse({ status: "reset" }))
      .mockResolvedValueOnce(jsonResponse(twoSettingConfig(5, 6)));

    render(<ConfigPanel />);

    await screen.findByRole("button", { name: /reset category to defaults/i });
    const numberInputs = screen.getAllByRole("spinbutton") as HTMLInputElement[];
    fireEvent.change(numberInputs[0], { target: { value: "8" } });
    fireEvent.change(numberInputs[1], { target: { value: "9" } });
    expect(screen.getAllByText(hasText("2 unsaved changes")).length).toBeGreaterThan(0);

    fireEvent.click(
      screen.getAllByRole("button", { name: /reset setting to defaults/i })[0],
    );

    await waitFor(() =>
      expect(
        screen.getByText(/configuration overrides reset successfully/i),
      ).toBeTruthy(),
    );
    const resetCall = fetchMock.mock.calls.find(
      ([url, init]) => String(url).endsWith("/config/reset") && init?.method === "POST",
    );
    expect(resetCall).toBeTruthy();
    expect(requestTenant(resetCall)).toBe("tenant-a");
    expect(requestBody(resetCall).keys).toEqual(["rag_final_top_k"]);
    expect(screen.getAllByText(hasText("1 unsaved change")).length).toBeGreaterThan(0);
    expect((screen.getAllByRole("spinbutton") as HTMLInputElement[])[1].value).toBe("9");
  });

  it("changes the getConfig callback when tenant changes so consumers reload", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock
      .mockResolvedValueOnce(jsonResponse(twoSettingConfig(5, 6)))
      .mockResolvedValueOnce(jsonResponse(twoSettingConfig(7, 8)));

    const { rerender } = render(<FetchOnConfigCallback />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

    tenantState.tenantId = "tenant-b";
    rerender(<FetchOnConfigCallback />);

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(requestTenant(fetchMock.mock.calls[0])).toBe("tenant-a");
    expect(requestTenant(fetchMock.mock.calls[1])).toBe("tenant-b");
  });
});
