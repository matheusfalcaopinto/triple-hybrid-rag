import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useTenant } from "../context/useTenant";
import type { ReviewQueueItem } from "../types";
import { ReviewQueue } from "./ReviewQueue";

vi.mock("../context/useTenant", () => ({ useTenant: vi.fn() }));
const mockUseTenant = vi.mocked(useTenant);

function selectTenant(tenantId: string, subjectId = "reviewer") {
  mockUseTenant.mockReturnValue({ tenantId, subjectId } as ReturnType<
    typeof useTenant
  >);
}

function fact(tenantId: string, factId: string): ReviewQueueItem {
  return {
    tenant_id: tenantId,
    fact_id: factId,
    document_id: `document-${factId}`,
    fact_text: "Supported fact",
    subject: factId,
    predicate: "has",
    object_value: "evidence",
    confidence: 0.7,
    status: "review_required",
    claim_ids: [],
    metadata: {},
  };
}

function requestPath(input: unknown): string {
  return new URL(String(input), "http://localhost").pathname;
}

function requestBody(options?: RequestInit): Record<string, unknown> {
  return JSON.parse(String(options?.body ?? "{}")) as Record<string, unknown>;
}

function jsonResponse(payload: unknown) {
  return new Response(JSON.stringify(payload), {
    headers: { "Content-Type": "application/json" },
  });
}

function deferredResponse() {
  let resolve!: (value: Response) => void;
  const promise = new Promise<Response>((fulfill) => {
    resolve = fulfill;
  });
  return { promise, resolve };
}

function requestTenant(options?: RequestInit) {
  return new Headers(options?.headers).get("X-Tenant-ID");
}

beforeEach(() => {
  selectTenant("tenant-a");
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ReviewQueue request ownership", () => {
  it("ignores a late tenant A queue response after tenant B has loaded", async () => {
    const a = deferredResponse();
    const b = deferredResponse();
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation((_url, options) =>
        requestTenant(options) === "tenant-a" ? a.promise : b.promise,
      );
    const { rerender } = render(<ReviewQueue />);
    await waitFor(() => expect(fetch).toHaveBeenCalledTimes(1));
    const oldSignal = fetch.mock.calls[0][1]?.signal;
    selectTenant("tenant-b");
    rerender(<ReviewQueue />);
    await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
    await act(async () => {
      b.resolve(
        jsonResponse({ candidate_facts: [fact("tenant-b", "fact-b")] }),
      );
    });
    expect(await screen.findByText("fact-b")).toBeTruthy();
    await act(async () => {
      a.resolve(
        jsonResponse({ candidate_facts: [fact("tenant-a", "fact-a")] }),
      );
    });
    expect(screen.queryByText("fact-a")).toBeNull();
    expect(screen.getByText("fact-b")).toBeTruthy();
    expect(oldSignal?.aborted).toBe(true);
  });

  it("clears the previous candidate and decision reason while the next tenant loads", async () => {
    const b = deferredResponse();
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_url, options) =>
        requestTenant(options) === "tenant-b"
          ? b.promise
          : jsonResponse({ candidate_facts: [fact("tenant-a", "fact-a")] }),
      );
    const { rerender } = render(<ReviewQueue />);
    expect(await screen.findByText("fact-a")).toBeTruthy();
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "tenant A private reason" },
    });
    selectTenant("tenant-b");
    rerender(<ReviewQueue />);
    expect(screen.queryByText("fact-a")).toBeNull();
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
    await act(async () => {
      b.resolve(
        jsonResponse({ candidate_facts: [fact("tenant-b", "fact-b")] }),
      );
    });
    expect(await screen.findByText("fact-b")).toBeTruthy();
    expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe(
      "reviewed source evidence",
    );
    expect(
      fetch.mock.calls.some(([, options]) => options?.method === "POST"),
    ).toBe(false);
  });

  it("does not publish or reload an old tenant decision after switching tenants", async () => {
    const decision = deferredResponse();
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_url, options) => {
        if (options?.method === "POST") return decision.promise;
        const tenant = requestTenant(options) ?? "";
        return jsonResponse({
          candidate_facts: [
            fact(tenant, tenant === "tenant-a" ? "fact-a" : "fact-b"),
          ],
        });
      });
    const { rerender } = render(<ReviewQueue />);
    expect(await screen.findByText("fact-a")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    await waitFor(() =>
      expect(
        fetch.mock.calls.some(([, options]) => options?.method === "POST"),
      ).toBe(true),
    );
    const decisionOptions = fetch.mock.calls.find(
      ([, options]) => options?.method === "POST",
    )?.[1];
    expect(requestTenant(decisionOptions)).toBe("tenant-a");
    selectTenant("tenant-b");
    rerender(<ReviewQueue />);
    expect(await screen.findByText("fact-b")).toBeTruthy();
    await act(async () => {
      decision.resolve(
        jsonResponse({ candidate_fact: fact("tenant-a", "fact-a") }),
      );
    });
    expect(screen.queryByText("fact-a approved by reviewer")).toBeNull();
    expect(screen.queryByText("fact-a")).toBeNull();
    expect(screen.getByText("fact-b")).toBeTruthy();
    expect(
      fetch.mock.calls.filter(
        ([, options]) =>
          requestTenant(options) === "tenant-a" && options?.method !== "POST",
      ),
    ).toHaveLength(1);
    expect(decisionOptions?.signal?.aborted).toBe(true);
  });

  it("clears a completed decision message on tenant change", async () => {
    let approved = false;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, options) => {
      if (options?.method === "POST") {
        approved = true;
        return jsonResponse({ candidate_fact: fact("tenant-a", "fact-a") });
      }
      return jsonResponse({
        candidate_facts: approved ? [] : [fact("tenant-a", "fact-a")],
      });
    });
    const { rerender } = render(<ReviewQueue />);
    expect(await screen.findByText("fact-a")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(await screen.findByText("fact-a approved by reviewer")).toBeTruthy();
    selectTenant("tenant-b");
    rerender(<ReviewQueue />);
    expect(screen.queryByText("fact-a approved by reviewer")).toBeNull();
  });

  it("resets state when the authenticated subject changes within one tenant", async () => {
    const next = deferredResponse();
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ candidate_facts: [fact("tenant-a", "fact-a")] }),
      )
      .mockReturnValue(next.promise);
    const { rerender } = render(<ReviewQueue />);
    expect(await screen.findByText("fact-a")).toBeTruthy();
    selectTenant("tenant-a", "another-reviewer");
    rerender(<ReviewQueue />);
    expect(screen.queryByText("fact-a")).toBeNull();
    await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
    await act(async () => {
      next.resolve(jsonResponse({ candidate_facts: [] }));
    });
  });

  it("publishes a reviewed candidate through the promotion endpoint with fingerprint evidence", async () => {
    const queued = fact("tenant-a", "candidate-1") as ReviewQueueItem & {
      evidence_fingerprint: string;
    };
    queued.evidence_fingerprint = "top-level-fingerprint-v2";
    queued.metadata = {
      source_count: 1,
      expected_fingerprint: "metadata-fingerprint-v1",
      rag_graph_promotion_policy: "manual_single_source_v1",
      conflict_policy: "keep-both",
      evidence: [
        {
          document_id: "doc-1",
          occurrence_id: "occ-1",
          page: 3,
          snippet: "quoted evidence",
        },
      ],
    };
    let published = false;
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_url, options) => {
        if (options?.method === "POST") {
          published = true;
          return jsonResponse({ status: "promoted" });
        }
        return jsonResponse({ candidate_facts: published ? [] : [queued] });
      });

    render(<ReviewQueue />);

    expect(await screen.findByText("single source")).toBeTruthy();
    expect(screen.getByText(/1 \(single source\)/i)).toBeTruthy();
    expect(screen.getByText("manual_single_source_v1")).toBeTruthy();
    expect(screen.getByText("keep-both")).toBeTruthy();
    expect(screen.getByText(/page 3/i)).toBeTruthy();
    expect(screen.getByText(/occurrence occ-1/i)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Publish" }));

    await waitFor(() =>
      expect(
        screen.getByText("candidate-1 published to graph by reviewer"),
      ).toBeTruthy(),
    );
    const publishCall = fetch.mock.calls.find(
      ([url, options]) =>
        options?.method === "POST" &&
        requestPath(url) ===
          "/v1/ingestion/review/candidate-facts/candidate-1/promote",
    );
    expect(publishCall).toBeTruthy();
    expect(requestTenant(publishCall?.[1])).toBe("tenant-a");
    expect(requestBody(publishCall?.[1]).expected_fingerprint).toBe(
      "top-level-fingerprint-v2",
    );
    expect(
      fetch.mock.calls.some(
        ([url, options]) =>
          options?.method === "POST" &&
          requestPath(url) === "/v1/review/decide",
      ),
    ).toBe(false);
  });

  it("includes top-level evidence fingerprint when approving a candidate", async () => {
    const queued = fact("tenant-a", "candidate-approve") as ReviewQueueItem & {
      evidence_fingerprint: string;
    };
    queued.evidence_fingerprint = "approval-fingerprint";
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_url, options) => {
        if (options?.method === "POST") {
          return jsonResponse({ candidate_fact: queued });
        }
        return jsonResponse({ candidate_facts: [queued] });
      });

    render(<ReviewQueue />);

    expect(await screen.findByText("candidate-approve")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));

    await waitFor(() =>
      expect(
        screen.getByText("candidate-approve approved by reviewer"),
      ).toBeTruthy(),
    );
    const decisionCall = fetch.mock.calls.find(
      ([url, options]) =>
        options?.method === "POST" && requestPath(url) === "/v1/review/decide",
    );
    expect(decisionCall).toBeTruthy();
    expect(requestBody(decisionCall?.[1]).expected_fingerprint).toBe(
      "approval-fingerprint",
    );
  });

  it("offers an override when approval gates fail and retries with the override reason", async () => {
    const queued = fact("tenant-a", "candidate-gated") as ReviewQueueItem & {
      evidence_fingerprint: string;
    };
    queued.evidence_fingerprint = "gated-fingerprint";
    let postCount = 0;
    let approved = false;
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_url, options) => {
        if (options?.method === "POST") {
          postCount += 1;
          if (postCount === 1) {
            return new Response(
              JSON.stringify({
                detail: {
                  reason: "override_required",
                  failed_gates: ["missing_evidence", "needs_corroboration"],
                },
              }),
              {
                status: 409,
                headers: { "Content-Type": "application/json" },
              },
            );
          }
          approved = true;
          return jsonResponse({ candidate_fact: queued });
        }
        return jsonResponse({ candidate_facts: approved ? [] : [queued] });
      });

    render(<ReviewQueue />);

    expect(await screen.findByText("candidate-gated")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));

    expect(
      await screen.findByText(/Approval requires an override/i),
    ).toBeTruthy();
    expect(screen.getByText(/missing_evidence, needs_corroboration/i)).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Override Reason"), {
      target: { value: "Reviewed corroborating source manually" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Approve with override" }),
    );

    expect(
      await screen.findByText("candidate-gated approved by reviewer"),
    ).toBeTruthy();
    const decisionCalls = fetch.mock.calls.filter(
      ([url, options]) =>
        options?.method === "POST" && requestPath(url) === "/v1/review/decide",
    );
    expect(decisionCalls).toHaveLength(2);
    expect(requestBody(decisionCalls[0][1]).override_reason).toBeUndefined();
    expect(requestBody(decisionCalls[1][1])).toMatchObject({
      expected_fingerprint: "gated-fingerprint",
      override_reason: "Reviewed corroborating source manually",
    });
  });
});
