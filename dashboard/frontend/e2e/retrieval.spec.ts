import { test, expect, type Page } from "@playwright/test";

import { stubCommonRoutes } from "./_fixtures";

/**
 * Retrieval (Query Interface) — smoke test.
 *
 * Stubs /v1/query so the search path can be exercised without a
 * running backend, and verifies the page renders and a basic search
 * returns a result card.
 */

async function stubRetrieve(page: Page) {
  await page.route(/\/v1\/query(?:\?.*)?$/, async (route) => {
    const request = route.request();
    if (request.method() !== "POST") {
      return route.fallback();
    }
    const payload = request.postDataJSON() as { query?: string };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        query: payload.query ?? "",
        results: [
          {
            chunk_id: "chunk-retrieval-smoke",
            document_id: "document-retrieval-smoke",
            text: "Stubbed retrieval result for query.",
            lexical_score: 0.42,
            semantic_score: 0.51,
            graph_score: 0.18,
            rrf_score: 0.37,
            rerank_score: null,
            final_score: 0.42,
            metadata: {},
          },
        ],
        total_results: 1,
        channels: { semantic: 1, lexical: 1, graph: 0 },
        generation_status: "not_run",
        answer_status: "retrieval_only",
        verification_status: "not_run",
        trace_id: "trace-retrieval-smoke",
      }),
    });
  });
}

test.describe("Retrieval (Query Interface)", () => {
  test.beforeEach(async ({ page }) => {
    await stubCommonRoutes(page);
    await stubRetrieve(page);
    await page.goto("/");
  });

  test("navigates to the Query Interface and renders the heading", async ({
    page,
  }) => {
    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    await expect(page.locator("h2")).toContainText("Query Interface");
  });

  test("search input + search button are visible on the retrieval page", async ({
    page,
  }) => {
    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    await expect(
      page.locator('input[placeholder="Enter your query..."]'),
    ).toBeVisible();
    await expect(page.getByRole("button", { name: /Search/ })).toBeVisible();
  });

  test("submitting a query renders a result card from the stubbed /v1/query", async ({
    page,
  }) => {
    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    await page
      .locator('input[placeholder="Enter your query..."]')
      .fill("smoke test query");
    await page.getByRole("button", { name: /Search/ }).click();
    await expect(page.locator(".result-card")).toBeVisible();
    await expect(page.locator(".result-card")).toContainText(
      "Stubbed retrieval result",
    );
  });

  test("result feedback sends tenant-scoped payload and waits for persistence response", async ({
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
            feedback_id: "feedback-result-1",
            tenant_id: feedbackTenant,
            trace_id: "trace-retrieval-smoke",
            subject: "server-resolved-user",
            target_kind: "result",
            target_id: "chunk-retrieval-smoke",
            rating: 1,
            outcome: "helpful",
            comment: "sha256:redacted",
            persistence: {
              status: "persisted",
              target: "rag_dashboard_feedback",
              reason: "ok",
            },
          },
        }),
      });
    });

    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    await page
      .locator('input[placeholder="Enter your query..."]')
      .fill("feedback payload query");
    await page.getByRole("button", { name: /Search/ }).click();
    const resultCard = page.locator(".result-card").first();
    await expect(resultCard).toContainText("Stubbed retrieval result");

    await resultCard
      .getByLabel("Result 1 feedback comment")
      .fill("useful citation ordering");
    await resultCard
      .getByRole("button", { name: "Helpful", exact: true })
      .click();
    await resultCard.getByRole("button", { name: "Submit Feedback" }).click();

    await expect(resultCard.getByText("Feedback persisted")).toBeVisible();
    expect(feedbackTenant).toBe("default");
    expect(feedbackPayload).toMatchObject({
      trace_id: "trace-retrieval-smoke",
      target_kind: "result",
      target_id: "chunk-retrieval-smoke",
      rating: 1,
      outcome: "helpful",
      tags: ["result"],
      comment: "useful citation ordering",
    });
    expect(feedbackPayload).not.toHaveProperty("subject");
  });

  test("result feedback requires a rating before submitting", async ({
    page,
  }) => {
    let feedbackRequests = 0;
    await page.route(/\/v1\/feedback(?:\?.*)?$/, async (route) => {
      feedbackRequests += 1;
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({}),
      });
    });

    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    await page
      .locator('input[placeholder="Enter your query..."]')
      .fill("feedback invalid query");
    await page.getByRole("button", { name: /Search/ }).click();
    const resultCard = page.locator(".result-card").first();
    await expect(resultCard).toContainText("Stubbed retrieval result");

    await expect(
      resultCard.getByRole("button", { name: "Submit Feedback" }),
    ).toBeDisabled();
    expect(feedbackRequests).toBe(0);
  });

  test("result feedback surfaces backend errors and allows retry", async ({
    page,
  }) => {
    let attempts = 0;
    await page.route(/\/v1\/feedback(?:\?.*)?$/, async (route) => {
      attempts += 1;
      if (attempts === 1) {
        await route.fulfill({
          status: 503,
          contentType: "application/json",
          body: JSON.stringify({
            detail: {
              reason: "feedback_persistence_failed",
              error: "database unavailable",
            },
          }),
        });
        return;
      }
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({
          api_version: "v1",
          feedback: {
            feedback_id: "feedback-retry",
            tenant_id: "default",
            trace_id: "trace-retrieval-smoke",
            subject: "server-resolved-user",
            target_kind: "result",
            target_id: "chunk-retrieval-smoke",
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

    await page
      .locator("nav.sidebar-nav")
      .getByText("Query Interface", { exact: true })
      .click();
    await page
      .locator('input[placeholder="Enter your query..."]')
      .fill("feedback error query");
    await page.getByRole("button", { name: /Search/ }).click();
    const resultCard = page.locator(".result-card").first();
    await expect(resultCard).toContainText("Stubbed retrieval result");

    await resultCard.getByRole("button", { name: "Not helpful" }).click();
    await resultCard.getByRole("button", { name: "Submit Feedback" }).click();
    await expect(resultCard.getByRole("alert")).toContainText(
      "feedback_persistence_failed: database unavailable",
    );

    await resultCard.getByRole("button", { name: "Submit Feedback" }).click();
    await expect(resultCard.getByText("Feedback persisted")).toBeVisible();
    expect(attempts).toBe(2);
  });
});
