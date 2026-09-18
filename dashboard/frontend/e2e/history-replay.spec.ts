import { test, expect, type Page } from "@playwright/test";

import { stubCommonRoutes } from "./_fixtures";

interface HistoryEntry {
  id: string;
  query: string;
  results_count: number;
  timestamp: string;
}

async function installHistoryRoutes(page: Page) {
  const entries: HistoryEntry[] = [];

  await page.route(/\/v1\/history(?:\/([^?]+))?(?:\?.*)?$/, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const method = request.method();
    const entryId = url.pathname.split("/").at(-1);

    if (method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          entries: [...entries].reverse(),
          total: entries.length,
        }),
      });
      return;
    }

    if (method === "POST") {
      const payload = request.postDataJSON() as {
        query: string;
        results_count: number;
      };
      const record: HistoryEntry = {
        id: `history-${entries.length + 1}`,
        query: payload.query,
        results_count: payload.results_count,
        timestamp: new Date().toISOString(),
      };
      entries.push(record);
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(record),
      });
      return;
    }

    if (method === "DELETE" && entryId && entryId !== "history") {
      const index = entries.findIndex((entry) => entry.id === entryId);
      if (index >= 0) entries.splice(index, 1);
      await route.fulfill({
        status: index >= 0 ? 200 : 404,
        contentType: "application/json",
        body: JSON.stringify(
          index >= 0
            ? { deleted: entryId, status: "deleted" }
            : { detail: "History entry not found" },
        ),
      });
      return;
    }

    if (method === "DELETE") {
      const cleared = entries.length;
      entries.splice(0, entries.length);
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ cleared, status: "cleared" }),
      });
      return;
    }

    await route.fallback();
  });

  await page.route("**/v1/query", async (route) => {
    const payload = route.request().postDataJSON() as { query: string };
    entries.push({
      id: `history-${entries.length + 1}`,
      query: payload.query,
      results_count: 1,
      timestamp: new Date().toISOString(),
    });
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        query: payload.query,
        results: [
          {
            chunk_id: "chunk-history-replay",
            document_id: "document-history-replay",
            text: "Deterministic replay result",
            lexical_score: 0.1,
            semantic_score: 0.2,
            graph_score: 0.3,
            rrf_score: 0.4,
            rerank_score: null,
            final_score: 0.5,
            metadata: {},
          },
        ],
        total_results: 1,
        channels: { semantic: 1, lexical: 1, graph: 1 },
        generation_status: "not_run",
        answer_status: "retrieval_only",
        verification_status: "not_run",
      }),
    });
  });
}

async function seedHistory(page: Page, query: string, resultsCount: number) {
  await page.evaluate(
    async ({ seededQuery, seededResultsCount }) => {
      await fetch("/v1/history", {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-ID": "default",
        },
        body: JSON.stringify({
          query: seededQuery,
          results_count: seededResultsCount,
        }),
      });
    },
    { seededQuery: query, seededResultsCount: resultsCount },
  );
}

test.describe("Query History and Replay", () => {
  test.beforeEach(async ({ page }) => {
    await stubCommonRoutes(page);
    await installHistoryRoutes(page);
    await page.goto("/");
  });

  test("history panel shows empty state when no queries", async ({ page }) => {
    await page
      .locator("nav.sidebar-nav")
      .getByText("History", { exact: true })
      .click();
    await expect(page.getByText("No query history yet")).toBeVisible();
  });

  test("history panel lists query entries with replay button", async ({
    page,
  }) => {
    await seedHistory(page, "What is RAG?", 5);
    await seedHistory(page, "How does vector search work?", 3);

    await page
      .locator("nav.sidebar-nav")
      .getByText("History", { exact: true })
      .click();
    await page.waitForSelector("table tbody tr");

    const rows = page.locator("table tbody tr");
    await expect(rows).toHaveCount(2);
    await expect(rows.first().locator("td").first()).toContainText(
      "How does vector search work?",
    );
    await expect(
      rows.first().getByRole("button", { name: /Replay/ }),
    ).toBeVisible();
  });

  test("successful query execution creates history and replay fills retrieval input", async ({
    page,
  }) => {
    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    const queryInput = page.locator('input[placeholder="Enter your query..."]');
    await queryInput.fill("machine learning basics");
    await page.getByRole("button", { name: /Search/ }).click();
    await expect(page.locator(".result-card")).toBeVisible();

    await page
      .locator("nav.sidebar-nav")
      .getByText("History", { exact: true })
      .click();
    await page.waitForSelector("table tbody tr");
    await expect(page.locator("table tbody tr").first()).toContainText(
      "machine learning basics",
    );

    await page
      .getByRole("button", { name: /Replay/ })
      .first()
      .click();

    await expect(page.locator("h2")).toContainText("Query Interface");
    await expect(
      page.locator('input[placeholder="Enter your query..."]'),
    ).toHaveValue("machine learning basics");
  });

  test("clear history removes all entries", async ({ page }) => {
    await seedHistory(page, "test query", 1);

    await page
      .locator("nav.sidebar-nav")
      .getByText("History", { exact: true })
      .click();
    await page.waitForSelector("table tbody tr");
    await page.getByRole("button", { name: "Clear All History" }).click();

    await expect(page.getByText("No query history yet")).toBeVisible();
  });

  test("route jumping navigates to retrieval page on replay", async ({
    page,
  }) => {
    await seedHistory(page, "deep learning transformers", 7);

    await page
      .locator("nav.sidebar-nav")
      .getByText("History", { exact: true })
      .click();
    await page.waitForSelector("table tbody tr");
    await page
      .getByRole("button", { name: /Replay/ })
      .first()
      .click();

    await expect(page.locator("h2")).toContainText("Query Interface");
    await expect(
      page.locator('input[placeholder="Enter your query..."]'),
    ).toHaveValue("deep learning transformers");
  });

  test("history feedback sends entry-scoped payload with tenant header", async ({
    page,
  }) => {
    let feedbackPayload: Record<string, unknown> | null = null;
    let feedbackTenant: string | undefined;
    await page.route(/\/v1\/feedback(?:\?.*)?$/, async (route) => {
      feedbackTenant = route.request().headers()["x-tenant-id"];
      feedbackPayload = route.request().postDataJSON() as Record<
        string,
        unknown
      >;
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({
          api_version: "v1",
          feedback: {
            feedback_id: "feedback-history-1",
            tenant_id: feedbackTenant,
            trace_id: null,
            subject: "server-resolved-user",
            target_kind: "history",
            target_id: "history-1",
            rating: -1,
            outcome: "not_helpful",
            comment: null,
            persistence: {
              status: "persisted",
              target: "rag_dashboard_feedback",
              reason: "ok",
            },
          },
        }),
      });
    });
    await seedHistory(page, "feedback history query", 2);

    await page
      .locator("nav.sidebar-nav")
      .getByText("History", { exact: true })
      .click();
    await page.waitForSelector("table tbody tr");
    const row = page.locator("table tbody tr").first();
    await row.getByRole("button", { name: "Not helpful" }).click();
    await row.getByRole("button", { name: "Submit Feedback" }).click();

    await expect(row.getByText("Feedback persisted")).toBeVisible();
    expect(feedbackTenant).toBe("default");
    expect(feedbackPayload).toMatchObject({
      target_kind: "history",
      target_id: "history-1",
      rating: -1,
      outcome: "not_helpful",
      tags: ["history"],
      comment: "",
    });
    expect(feedbackPayload).not.toHaveProperty("subject");
  });
});
