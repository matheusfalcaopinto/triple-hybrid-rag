import { StrictMode } from "react";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useTenant } from "../context/useTenant";
import type { IngestionJob } from "../hooks/useApi";
import { FileUpload } from "./FileUpload";

vi.mock("../context/useTenant", () => ({ useTenant: vi.fn() }));

function selectScope(tenantId: string, subjectId = "subject-a") {
  vi.mocked(useTenant).mockReturnValue({ tenantId, subjectId } as ReturnType<
    typeof useTenant
  >);
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((fulfill) => {
    resolve = fulfill;
  });
  return { promise, resolve };
}

function jsonResponse(value: unknown, status = 200): Response {
  return new Response(JSON.stringify(value), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function job(
  id: string,
  name: string,
  status: IngestionJob["status"] = "completed",
): IngestionJob {
  return {
    job_id: id,
    file_name: name,
    file_type: "txt",
    status,
    progress: status === "completed" ? 1 : 0,
    stages: [],
    created_at: "2026-09-15T00:00:00Z",
    updated_at: "2026-09-15T00:00:00Z",
  };
}

const routes = new Map<string, (options?: RequestInit) => Promise<Response>>();
const requests: Array<{
  tenant: string | null;
  path: string;
  body?: BodyInit | null;
}> = [];
const jobs = new Map<string, IngestionJob[]>();

function hold(tenant: string, path: string) {
  const response = deferred<Response>();
  routes.set(`${tenant}:${path}`, () => response.promise);
  return response;
}

function selectFile(name: string) {
  const input = document.querySelector('.upload-zone input[type="file"]');
  if (!(input instanceof HTMLInputElement))
    throw new Error("Upload input missing");
  fireEvent.change(input, {
    target: {
      files: [new File(["synthetic text"], name, { type: "text/plain" })],
    },
  });
}

function fileWithRelativePath(name: string, relativePath: string): File {
  const file = new File(["synthetic text"], name, {
    type: "text/plain",
    lastModified: 1,
  });
  Object.defineProperty(file, "webkitRelativePath", { value: relativePath });
  return file;
}

function uploadInputs(): HTMLInputElement[] {
  const inputs = Array.from(
    document.querySelectorAll('.upload-zone input[type="file"]'),
  );
  if (inputs.some((input) => !(input instanceof HTMLInputElement)))
    throw new Error("Upload input missing");
  return inputs as HTMLInputElement[];
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
  });
}

beforeEach(() => {
  selectScope("tenant-a");
  routes.clear();
  requests.length = 0;
  jobs.clear();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const raw =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.href
            : input.url;
      const path = new URL(raw, "http://localhost").pathname;
      const tenant = new Headers(options?.headers).get("X-Tenant-ID");
      requests.push({ tenant, path, body: options?.body ?? null });
      expect(options?.credentials).toBe("include");
      const route = routes.get(`${tenant}:${path}`);
      if (route) return route(options);
      if (path === "/api/ingest/jobs")
        return jsonResponse({ jobs: jobs.get(tenant ?? "") ?? [] });
      if (path === "/api/config")
        return jsonResponse({
          config: { rag_semantic_chunking_preserve_tables: { value: false } },
        });
      if (path === "/v1/ingestion/capabilities")
        return jsonResponse({
          code_aware: { enabled: true },
          feed_ingestion: { enabled: true },
        });
      throw new Error(`Unexpected request: ${path}`);
    }),
  );
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  window.localStorage.clear();
  vi.unstubAllGlobals();
});

describe("FileUpload with real ingestion hooks", () => {
  it("shows a persisted OCR warning while keeping visual ingestion completed", async () => {
    const completed = job("visual-warning", "figure.png");
    completed.result = {
      warnings: [
        "OCR text did not meet the quality threshold; visual content is available.",
      ],
    };
    jobs.set("tenant-a", [completed]);
    render(<FileUpload />);
    await flush();
    expect(screen.getByText("Completed")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain(
      "visual content is available",
    );
  });

  it("does not show completion from accepted metadata while the durable job is still pending", async () => {
    const accepted = job(
      "accepted-only",
      "accepted-but-running.pdf",
      "pending",
    );
    accepted.result = { document_id: "accepted-file-only" };
    jobs.set("tenant-a", [accepted]);
    render(<FileUpload />);
    await flush();
    expect(screen.getByText("Pending")).toBeTruthy();
    expect(screen.queryByText("Ingestion Complete")).toBeNull();
  });

  it("shows indeterminate progress instead of 0% when a processing job has no known denominator", async () => {
    const accepted = job(
      "processing-content-ready",
      "content-ready-graph-running.pdf",
      "processing",
    );
    accepted.result = { document_id: "accepted-file-only" };
    Object.assign(accepted, {
      current_stage: "entity_extraction",
      content_status: "ready",
      extraction_status: "processing",
      counters: { entity_extraction: { completed: 0 } },
    });
    jobs.set("tenant-a", [accepted]);

    const { container } = render(<FileUpload />);
    await flush();

    expect(screen.getByText("Processing")).toBeTruthy();
    expect(screen.getByText("In progress")).toBeTruthy();
    expect(screen.getByText("Current stage: entity_extraction")).toBeTruthy();
    expect(screen.getByText("ready")).toBeTruthy();
    expect(screen.queryByText("0%")).toBeNull();
    expect(screen.queryByText("Ingestion Complete")).toBeNull();
    expect(container.querySelector(".progress-bar")).toBeNull();
  });

  it("shows determinate progress only when counters include a known denominator", async () => {
    const withCounters = job(
      "processing-with-total",
      "known-denominator.pdf",
      "processing",
    );
    Object.assign(withCounters, {
      current_stage: "ocr",
      counters: { ocr: { completed: 2, total: 4 } },
    });
    jobs.set("tenant-a", [withCounters]);

    const { container } = render(<FileUpload />);
    await flush();

    expect(screen.getByText(/50% · 2\/4/)).toBeTruthy();
    expect(screen.getByText("2 / 4")).toBeTruthy();
    expect(container.querySelector(".progress-bar")).toBeTruthy();
  });

  it("distinguishes graph relation candidates from published relations", async () => {
    const completed = job("graph-counts", "graph-ready.pdf", "completed");
    completed.result = { document_id: "graph-doc" };
    completed.entity_extraction_status = "completed";
    completed.entity_extraction_result = {
      entities: 3,
      mentions: 5,
      relations: 7,
      candidate_facts_total: 7,
      candidate_facts_pending: 4,
      published_relations: 2,
      status: "completed",
      fallback: false,
      provider: "qwen",
    };
    Object.assign(completed, { graph_status: "awaiting_review" });
    jobs.set("tenant-a", [completed]);

    render(<FileUpload />);
    await flush();

    expect(screen.getByText("Relation candidates")).toBeTruthy();
    expect(screen.getByText("Pending review")).toBeTruthy();
    expect(screen.getByText("Published relations")).toBeTruthy();
    expect(screen.queryByText("Relations")).toBeNull();
    expect(screen.getByText("awaiting_review")).toBeTruthy();
  });

  it("marks legacy relation counts as unknown publication state", async () => {
    const completed = job(
      "legacy-graph-counts",
      "legacy-graph.pdf",
      "completed",
    );
    completed.result = { document_id: "legacy-graph-doc" };
    completed.entity_extraction_status = "completed";
    completed.entity_extraction_result = {
      entities: 1,
      mentions: 1,
      relations: 2,
      status: "completed",
      fallback: false,
      provider: "legacy",
    };
    jobs.set("tenant-a", [completed]);

    render(<FileUpload />);
    await flush();

    expect(screen.getByText("Relation candidates")).toBeTruthy();
    expect(screen.getByText("Publication")).toBeTruthy();
    expect(screen.getByText("unknown")).toBeTruthy();
    expect(screen.queryByText("Published relations")).toBeNull();
  });

  it("advertises all required minimal file formats without legacy DOC/XLS upload entries", async () => {
    render(<FileUpload />);
    await flush();
    const input = document.querySelector('.upload-zone input[type="file"]');
    if (!(input instanceof HTMLInputElement))
      throw new Error("Upload input missing");
    const acceptEntries = input.accept.split(",").map((entry) => entry.trim());
    expect(acceptEntries).toEqual(
      expect.arrayContaining([
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".txt",
        ".md",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tiff",
        ".tif",
        ".bmp",
      ]),
    );
    expect(acceptEntries).not.toContain(".doc");
    expect(acceptEntries).not.toContain(".xls");
    expect(screen.getByText(/TIFF\/TIF/)).toBeTruthy();
    expect(screen.getByText(/BMP/)).toBeTruthy();
    expect(
      screen.getByText(/Legacy DOC and XLS files are not supported here/),
    ).toBeTruthy();
  });

  it("submits valid files in a batch while keeping invalid file feedback visible", async () => {
    routes.set("tenant-a:/v1/ingestion/batches", async () =>
      jsonResponse({ batch_id: "batch-a" }),
    );
    routes.set("tenant-a:/api/ingest/upload", async (options) => {
      const body = options?.body;
      if (!(body instanceof FormData))
        throw new Error("Expected multipart body");
      const relativePath = String(body.get("relative_path"));
      return jsonResponse({
        job_id: `job-${relativePath.replace(/[^a-z0-9]+/gi, "-")}`,
      });
    });
    render(<FileUpload />);
    await flush();
    const [input] = uploadInputs();
    fireEvent.change(input, {
      target: {
        files: [
          new File(["ok"], "alpha.txt", {
            type: "text/plain",
            lastModified: 1,
          }),
          new File(["old"], "legacy.doc", {
            type: "application/msword",
            lastModified: 1,
          }),
          new File(["ok"], "beta.md", {
            type: "text/markdown",
            lastModified: 1,
          }),
        ],
      },
    });
    expect(await screen.findByText("alpha.txt")).toBeTruthy();
    expect(await screen.findByText("beta.md")).toBeTruthy();
    const errorLabel = screen.getByText("Upload Error:");
    expect(errorLabel.parentElement?.textContent).toContain("legacy.doc");
    expect(
      requests.filter((r) => r.path === "/v1/ingestion/batches"),
    ).toHaveLength(1);
    expect(
      requests.filter((r) => r.path === "/api/ingest/upload"),
    ).toHaveLength(2);
  });

  it("keeps same-name selected files distinct when directory relative paths are unavailable", async () => {
    const manifestClientIds: string[] = [];
    const uploadClientIds: string[] = [];
    routes.set("tenant-a:/v1/ingestion/batches", async (options) => {
      const body = JSON.parse(String(options?.body));
      for (const file of body.files) {
        manifestClientIds.push(String(file.client_file_id));
      }
      return jsonResponse({ batch_id: "batch-duplicates" });
    });
    routes.set("tenant-a:/api/ingest/upload", async (options) => {
      const body = options?.body;
      if (!(body instanceof FormData))
        throw new Error("Expected multipart body");
      uploadClientIds.push(String(body.get("client_file_id")));
      return jsonResponse({ job_id: `job-${uploadClientIds.length}` });
    });

    render(<FileUpload />);
    await flush();
    const [input] = uploadInputs();
    const first = new File(["same"], "report.txt", {
      type: "text/plain",
      lastModified: 1,
    });
    const second = new File(["same"], "report.txt", {
      type: "text/plain",
      lastModified: 1,
    });
    fireEvent.change(input, { target: { files: [first, second] } });

    expect(await screen.findAllByText("report.txt")).toHaveLength(2);
    expect(manifestClientIds).toEqual(["report.txt:4:1", "report.txt:4:1:1"]);
    expect(uploadClientIds).toEqual(manifestClientIds);
    expect(new Set(manifestClientIds).size).toBe(2);
    expect(screen.queryByText(/duplicate_client_file_id/)).toBeNull();
  });

  it("explains when a selected directory was not enumerated by the browser", async () => {
    render(<FileUpload />);
    await flush();
    const [input] = uploadInputs();
    fireEvent.change(input, {
      target: {
        files: [new File([""], "folder", { type: "", lastModified: 1 })],
      },
    });

    const errorLabel = screen.getByText("Upload Error:");
    expect(errorLabel.parentElement?.textContent).toContain(
      "this browser did not expose its files",
    );
    expect(
      requests.filter((r) => r.path === "/api/ingest/upload"),
    ).toHaveLength(0);
  });

  it("enumerates directory selections past 100 files and reports the explicit batch limit", async () => {
    routes.set("tenant-a:/v1/ingestion/batches", async () =>
      jsonResponse({ batch_id: "batch-dir" }),
    );
    routes.set("tenant-a:/api/ingest/upload", async (options) => {
      const body = options?.body;
      if (!(body instanceof FormData))
        throw new Error("Expected multipart body");
      const relativePath = String(body.get("relative_path"));
      return jsonResponse({
        job_id: `job-${relativePath.replace(/[^a-z0-9]+/gi, "-")}`,
      });
    });
    render(<FileUpload />);
    await flush();
    const [, directoryInput] = uploadInputs();
    const files = Array.from({ length: 101 }, (_, index) =>
      fileWithRelativePath(
        `same-name-${index}.txt`,
        `root/sub-${index % 2}/same-name-${index}.txt`,
      ),
    );
    fireEvent.change(directoryInput, { target: { files } });
    expect(await screen.findByText("root/sub-0/same-name-0.txt")).toBeTruthy();
    const errorLabel = screen.getByText("Upload Error:");
    expect(errorLabel.parentElement?.textContent).toContain(
      "Batch limit is 100 files",
    );
    expect(
      requests.filter((r) => r.path === "/api/ingest/upload"),
    ).toHaveLength(100);
  });

  it.each(["legacy.doc", "legacy.xls"] as const)(
    "rejects %s locally with conversion guidance before upload",
    async (fileName) => {
      render(<FileUpload />);
      await flush();
      selectFile(fileName);
      await flush();
      const errorLabel = screen.getByText("Upload Error:");
      expect(errorLabel.parentElement?.textContent).toContain(
        "Legacy DOC and XLS files are not supported here",
      );
      expect(
        requests.filter((r) => r.path === "/api/ingest/upload"),
      ).toHaveLength(0);
    },
  );

  it("restores accepted batch items and their in-flight jobs after reload", async () => {
    window.localStorage.setItem(
      "thr-ingestion-batches:tenant-a:subject-a",
      JSON.stringify(["batch-restore"]),
    );
    routes.set("tenant-a:/v1/ingestion/batches/batch-restore", async () =>
      jsonResponse({
        batch_id: "batch-restore",
        status: "processing",
        accepted_files: 1,
        total_files: 1,
        files: [
          {
            client_file_id: "root/doc.txt:14:1",
            relative_path: "root/doc.txt",
            status: "accepted",
            job_id: "job-restored",
          },
        ],
        jobs: [{ job: job("job-restored", "root/doc.txt", "processing") }],
      }),
    );

    render(<FileUpload />);
    expect(await screen.findByText(/Restored 1 accepted batch/)).toBeTruthy();
    expect(screen.getByText(/1 accepted item/)).toBeTruthy();
    expect(screen.getByText("root/doc.txt")).toBeTruthy();
    expect(screen.getByText("Processing")).toBeTruthy();
  });

  it("reports reselected files already present in accepted batch manifests", async () => {
    window.localStorage.setItem(
      "thr-ingestion-batches:tenant-a:subject-a",
      JSON.stringify(["batch-restore"]),
    );
    routes.set("tenant-a:/v1/ingestion/batches/batch-restore", async () =>
      jsonResponse({
        batch_id: "batch-restore",
        files: [
          {
            client_file_id: "root/doc.txt:14:1",
            relative_path: "root/doc.txt",
            status: "accepted",
          },
        ],
      }),
    );
    routes.set("tenant-a:/v1/ingestion/batches", async () =>
      jsonResponse({ batch_id: "batch-new" }),
    );
    routes.set("tenant-a:/api/ingest/upload", async () =>
      jsonResponse({ job_id: "job-new" }),
    );

    render(<FileUpload />);
    expect(await screen.findByText(/Restored 1 accepted batch/)).toBeTruthy();
    const [, directoryInput] = uploadInputs();
    fireEvent.change(directoryInput, {
      target: { files: [fileWithRelativePath("doc.txt", "root/doc.txt")] },
    });

    expect(
      await screen.findByText(/already exist in accepted batch manifests/),
    ).toBeTruthy();
  });

  it("uses upload capabilities limits and retries failed jobs with tenant headers", async () => {
    jobs.set("tenant-a", [job("failed-a", "failed.txt", "failed")]);
    routes.set("tenant-a:/api/ingest/capabilities", async () =>
      jsonResponse({
        limits: {
          max_file_bytes: 5,
          max_batch_files: 2,
          max_batch_bytes: 10,
          upload_concurrency: 1,
        },
      }),
    );
    routes.set("tenant-a:/api/ingest/jobs/failed-a/retry", async () =>
      jsonResponse({
        job: job("failed-a", "failed.txt", "pending"),
      }),
    );

    render(<FileUpload />);
    await flush();
    await flush();

    expect(screen.getByText(/5 B per file/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await flush();

    const retry = requests.find(
      (r) => r.path === "/api/ingest/jobs/failed-a/retry",
    );
    expect(retry?.tenant).toBe("tenant-a");
    expect(screen.getByText("Pending")).toBeTruthy();
  });

  it("polls a pending durable job loaded after refresh until it reaches a terminal status", async () => {
    vi.useFakeTimers();
    jobs.set("tenant-a", [
      job("loaded-a", "loaded-after-refresh.txt", "processing"),
    ]);
    routes.set("tenant-a:/api/ingest/status/loaded-a", async () =>
      jsonResponse(job("loaded-a", "loaded-after-refresh.txt", "completed")),
    );
    render(<FileUpload />);
    await flush();
    expect(screen.getByText("loaded-after-refresh.txt")).toBeTruthy();
    expect(screen.getByText("Processing")).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    await flush();

    expect(
      requests.filter(
        (r) =>
          r.tenant === "tenant-a" && r.path === "/api/ingest/status/loaded-a",
      ),
    ).toHaveLength(1);
    expect(screen.getByText("Completed")).toBeTruthy();
  });

  it("does not overlap polling requests for a durable job loaded after refresh", async () => {
    vi.useFakeTimers();
    jobs.set("tenant-a", [
      job("slow-a", "slow-after-refresh.txt", "processing"),
    ]);
    const firstStatus = hold("tenant-a", "/api/ingest/status/slow-a");
    render(<FileUpload />);
    await flush();
    expect(screen.getByText("slow-after-refresh.txt")).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(
      requests.filter((r) => r.path === "/api/ingest/status/slow-a"),
    ).toHaveLength(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(
      requests.filter((r) => r.path === "/api/ingest/status/slow-a"),
    ).toHaveLength(1);

    await act(async () => {
      firstStatus.resolve(
        jsonResponse(job("slow-a", "slow-after-refresh.txt", "completed")),
      );
    });
    await flush();
    expect(screen.getByText("Completed")).toBeTruthy();
  });

  it("keeps polling loaded durable jobs after a transient status error without unhandled rejections", async () => {
    vi.useFakeTimers();
    jobs.set("tenant-a", [
      job("retry-a", "retry-after-error.txt", "processing"),
    ]);
    let calls = 0;
    routes.set("tenant-a:/api/ingest/status/retry-a", async () => {
      calls += 1;
      if (calls === 1)
        return jsonResponse({ detail: "temporary status failure" }, 503);
      return jsonResponse(job("retry-a", "retry-after-error.txt", "completed"));
    });
    render(<FileUpload />);
    await flush();
    expect(screen.getByText("retry-after-error.txt")).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    await flush();
    expect(screen.getByText("Processing")).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    await flush();
    expect(calls).toBe(2);
    expect(screen.getByText("Completed")).toBeTruthy();
  });

  it.each([
    ["tenant", 200],
    ["subject", 200],
    ["tenant", 400],
    ["subject", 400],
  ] as const)(
    "clears transient state on %s change and ignores a late HTTP %s upload",
    async (scope, status) => {
      const shared = job("shared-a", "persisted-tenant-a.txt");
      jobs.set("tenant-a", [shared]);
      const upload = hold("tenant-a", "/api/ingest/upload");
      const { rerender } = render(<FileUpload />);
      expect(await screen.findByText(shared.file_name)).toBeTruthy();
      fireEvent.change(screen.getByLabelText("Feed URL"), {
        target: { value: "https://example.test/private.xml" },
      });
      selectFile("pending-old-subject.txt");
      expect(await screen.findByText("Uploading...")).toBeTruthy();

      selectScope(scope === "tenant" ? "tenant-b" : "tenant-a", "subject-b");
      rerender(<FileUpload />);
      await flush();
      expect(screen.queryByText("Uploading...")).toBeNull();
      expect(
        (screen.getByLabelText("Feed URL") as HTMLInputElement).value,
      ).toBe("");
      if (scope === "subject") {
        // The new authenticated member may reload shared jobs of the same tenant.
        expect(await screen.findByText(shared.file_name)).toBeTruthy();
        expect(
          requests.filter(
            (r) => r.tenant === "tenant-a" && r.path === "/api/ingest/jobs",
          ),
        ).toHaveLength(2);
      } else {
        expect(screen.queryByText(shared.file_name)).toBeNull();
      }
      await act(async () => {
        upload.resolve(
          jsonResponse(
            status === 200
              ? { job_id: "late-upload-a" }
              : { detail: "old-user-upload-error" },
            status,
          ),
        );
      });
      expect(screen.queryByText("pending-old-subject.txt")).toBeNull();
      expect(screen.queryByText("old-user-upload-error")).toBeNull();
      expect(
        requests.filter((r) => r.path === "/api/ingest/upload"),
      ).toHaveLength(1);
    },
  );

  it("keeps the legacy feed fallback under StrictMode when scope is unchanged", async () => {
    routes.set("tenant-a:/v1/ingestion/feeds", async () =>
      jsonResponse({ detail: "missing new endpoint" }, 404),
    );
    routes.set("tenant-a:/v1/ingestion/feeds/poll", async () =>
      jsonResponse({
        job_id: "legacy-feed-a",
        status: "completed",
        summary: { items_total: 1 },
      }),
    );
    render(
      <StrictMode>
        <FileUpload />
      </StrictMode>,
    );
    await flush();
    fireEvent.change(screen.getByLabelText("Feed URL"), {
      target: { value: "https://example.test/current.xml" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Start feed ingestion" }),
    );
    expect(
      await screen.findByText("https://example.test/current.xml"),
    ).toBeTruthy();
    expect(screen.getByText("Completed")).toBeTruthy();
    expect(
      requests.filter(
        (r) => r.tenant === "tenant-a" && r.path === "/v1/ingestion/feeds",
      ),
    ).toHaveLength(1);
    expect(
      requests.filter(
        (r) => r.tenant === "tenant-a" && r.path === "/v1/ingestion/feeds/poll",
      ),
    ).toHaveLength(1);
  });

  it.each(["tenant", "subject", "unmount"] as const)(
    "does not start legacy feed fallback after %s before a 404 arrives",
    async (scope) => {
      const first = hold("tenant-a", "/v1/ingestion/feeds");
      const { rerender, unmount } = render(<FileUpload />);
      await flush();
      fireEvent.change(screen.getByLabelText("Feed URL"), {
        target: { value: "https://example.test/stale.xml" },
      });
      fireEvent.click(
        screen.getByRole("button", { name: "Start feed ingestion" }),
      );
      expect(await screen.findAllByText("Submitting...")).toHaveLength(2);

      if (scope === "unmount") {
        unmount();
      } else {
        selectScope(scope === "tenant" ? "tenant-b" : "tenant-a", "subject-b");
        rerender(<FileUpload />);
      }
      await flush();

      await act(async () => {
        first.resolve(jsonResponse({ detail: "missing new endpoint" }, 404));
      });
      await flush();

      expect(
        requests.filter((r) => r.path === "/v1/ingestion/feeds"),
      ).toHaveLength(1);
      expect(
        requests.filter((r) => r.path === "/v1/ingestion/feeds/poll"),
      ).toHaveLength(0);
      expect(screen.queryByText("stale.xml")).toBeNull();
      expect(screen.queryByText("missing new endpoint")).toBeNull();
    },
  );

  it.each(["tenant", "subject", "unmount"] as const)(
    "ignores a stale legacy feed fallback failure after %s",
    async (scope) => {
      routes.set("tenant-a:/v1/ingestion/feeds", async () =>
        jsonResponse({ detail: "missing new endpoint" }, 404),
      );
      const legacy = hold("tenant-a", "/v1/ingestion/feeds/poll");
      const { rerender, unmount } = render(<FileUpload />);
      await flush();
      fireEvent.change(screen.getByLabelText("Feed URL"), {
        target: { value: "https://example.test/stale-failure.xml" },
      });
      fireEvent.click(
        screen.getByRole("button", { name: "Start feed ingestion" }),
      );
      expect(await screen.findAllByText("Submitting...")).toHaveLength(2);
      await flush();
      expect(
        requests.filter((r) => r.path === "/v1/ingestion/feeds/poll"),
      ).toHaveLength(1);

      if (scope === "unmount") {
        unmount();
      } else {
        selectScope(scope === "tenant" ? "tenant-b" : "tenant-a", "subject-b");
        rerender(<FileUpload />);
      }
      await flush();

      await act(async () => {
        legacy.resolve(
          jsonResponse({ detail: "legacy feed failed for old scope" }, 503),
        );
      });
      await flush();

      expect(screen.queryByText("legacy feed failed for old scope")).toBeNull();
      expect(screen.queryByText("stale-failure.xml")).toBeNull();
    },
  );

  it.each(["code", "feed"] as const)(
    "clears %s submission state and ignores its late job after tenant switch",
    async (kind) => {
      const pending = hold(
        "tenant-a",
        kind === "code" ? "/v1/ingestion/code" : "/v1/ingestion/feeds",
      );
      const { rerender } = render(<FileUpload />);
      await flush();
      if (kind === "code") {
        const input = document.querySelector("#code-bundle");
        if (!(input instanceof HTMLInputElement))
          throw new Error("Bundle input missing");
        fireEvent.change(input, {
          target: {
            files: [
              new File(["code"], "old-code.zip", { type: "application/zip" }),
            ],
          },
        });
      } else {
        fireEvent.change(screen.getByLabelText("Feed URL"), {
          target: { value: "https://example.test/old.xml" },
        });
      }
      fireEvent.click(
        screen.getByRole("button", {
          name:
            kind === "code" ? "Start code ingestion" : "Start feed ingestion",
        }),
      );
      expect(await screen.findAllByText("Submitting...")).toHaveLength(2);
      selectScope("tenant-b");
      rerender(<FileUpload />);
      await flush();
      expect(screen.queryAllByText("Submitting...")).toHaveLength(0);
      await act(async () => {
        pending.resolve(jsonResponse({ job_id: `late-${kind}-a` }));
      });
      expect(screen.queryByText("old-code.zip")).toBeNull();
      expect(screen.queryByText("https://example.test/old.xml")).toBeNull();
      expect(
        (screen.getByLabelText("Feed URL") as HTMLInputElement).value,
      ).toBe("");
    },
  );

  it("ignores an old listing arriving after the new tenant listing", async () => {
    const listing = hold("tenant-a", "/api/ingest/jobs");
    jobs.set("tenant-b", [job("b", "tenant-b.txt")]);
    const { rerender } = render(<FileUpload />);
    await flush();
    selectScope("tenant-b");
    rerender(<FileUpload />);
    expect(await screen.findByText("tenant-b.txt")).toBeTruthy();
    await act(async () => {
      listing.resolve(jsonResponse({ jobs: [job("a", "old-tenant-a.txt")] }));
    });
    expect(screen.queryByText("old-tenant-a.txt")).toBeNull();
    expect(screen.getByText("tenant-b.txt")).toBeTruthy();
  });

  it.each(["tenant", "unmount"] as const)(
    "stops polling on %s change even with an outstanding status response",
    async (scope) => {
      routes.set("tenant-a:/api/ingest/upload", async () =>
        jsonResponse({ job_id: "poll-a" }),
      );
      const status = hold("tenant-a", "/api/ingest/status/poll-a");
      const { rerender, unmount } = render(<FileUpload />);
      await flush();
      vi.useFakeTimers();
      selectFile("poll-a.txt");
      await flush();
      expect(screen.queryByText("Uploading...")).toBeNull();
      expect(screen.getByText("poll-a.txt")).toBeTruthy();
      // Use the actual interval callback but deterministic time for the response race.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1000);
      });
      expect(
        requests.filter((r) => r.path.includes("/ingest/status/")),
      ).toHaveLength(1);
      if (scope === "tenant") {
        selectScope("tenant-b");
        rerender(<FileUpload />);
      } else {
        unmount();
      }
      await act(async () => {
        status.resolve(jsonResponse(job("poll-a", "late-status-a.txt")));
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000);
      });
      expect(
        requests.filter((r) => r.path.includes("/ingest/status/")),
      ).toHaveLength(1);
      expect(screen.queryByText("late-status-a.txt")).toBeNull();
      expect(screen.queryByText("poll-a.txt")).toBeNull();
    },
  );
});
