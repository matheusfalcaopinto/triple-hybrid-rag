import {
  expect,
  test,
  type Page,
  type Response as PlaywrightResponse,
} from "@playwright/test";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

interface RealFlowCredentials {
  email: string;
  password: string;
  tenant_a: string;
}

const enabled = process.env.THR_REAL_AGENT_FLOWS_E2E === "1";
const credentialsPath = process.env.THR_REAL_FLOW_CREDENTIALS_FILE;
const frontendUrl =
  process.env.THR_REAL_FLOW_FRONTEND_URL ?? "https://127.0.0.1:5183";
const artifactDir =
  process.env.THR_REAL_FLOW_ARTIFACT_DIR ??
  mkdtempSync(path.join(tmpdir(), "thr-real-agent-flows-"));

test.skip(
  !enabled,
  "Set THR_REAL_AGENT_FLOWS_E2E=1 with THR_REAL_FLOW_CREDENTIALS_FILE to run real chat/workforce/adversarial browser contracts.",
);

function readCredentials(): RealFlowCredentials {
  expect(
    credentialsPath,
    "THR_REAL_FLOW_CREDENTIALS_FILE is required",
  ).toBeTruthy();
  return JSON.parse(
    readFileSync(credentialsPath as string, "utf8"),
  ) as RealFlowCredentials;
}

function eventLogger(name: string) {
  const events: Array<Record<string, unknown>> = [];
  mkdirSync(artifactDir, { recursive: true });
  const artifactPath = path.join(artifactDir, `${name}.json`);
  const persist = () =>
    writeFileSync(artifactPath, JSON.stringify(events, null, 2), "utf8");
  const logResponse = async (step: string, response: PlaywrightResponse) => {
    const body = await response.json().catch(async () => ({
      text: (await response.text().catch(() => "")).slice(0, 2_000),
    }));
    events.push({ step, status: response.status(), ok: response.ok(), body });
    persist();
    return body as Record<string, unknown>;
  };
  const logEvent = (step: string, data: Record<string, unknown>) => {
    events.push({ step, ...data });
    persist();
  };
  return { events, artifactPath, logResponse, logEvent };
}


function parseSseTranscript(text: string): {
  eventTypes: string[];
  terminalEvent: string | null;
  answerLength: number;
  tokenLength: number;
  errorReason?: string;
} {
  const eventTypes: string[] = [];
  let terminalEvent: string | null = null;
  let answerLength = 0;
  let tokenLength = 0;
  let errorReason: string | undefined;
  for (const rawEvent of text.split(/\r?\n\r?\n/)) {
    const trimmed = rawEvent.trim();
    if (!trimmed) continue;
    let eventType = "message";
    const dataLines: string[] = [];
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventType = line.slice("event:".length).trim();
      }
      if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trimStart());
      }
    }
    let payload: Record<string, unknown> = {};
    if (dataLines.length > 0) {
      try {
        const parsed = JSON.parse(dataLines.join("\n"));
        if (parsed && typeof parsed === "object") {
          payload = parsed as Record<string, unknown>;
        }
      } catch {
        payload = {};
      }
    }
    const payloadEvent = typeof payload.event === "string" ? payload.event : null;
    const resolvedEvent = payloadEvent || eventType;
    eventTypes.push(resolvedEvent);
    if (resolvedEvent === "token" && typeof payload.token === "string") {
      tokenLength += payload.token.length;
    }
    if (resolvedEvent === "complete") {
      terminalEvent = "complete";
      if (typeof payload.answer === "string") answerLength = payload.answer.length;
    }
    if (resolvedEvent === "error") {
      terminalEvent = "error";
      const reason = typeof payload.reason === "string" ? payload.reason : undefined;
      const error = typeof payload.error === "string" ? payload.error : undefined;
      errorReason = [reason, error].filter(Boolean).join(": ") || "unknown_error";
    }
  }
  return { eventTypes, terminalEvent, answerLength, tokenLength, errorReason };
}

async function loginAndOpenChat(page: Page): Promise<string> {
  const credentials = readCredentials();
  await page.goto(frontendUrl, { waitUntil: "domcontentloaded" });
  await page.getByLabel("Email").fill(credentials.email);
  await page.getByLabel("Password").fill(credentials.password);
  await page.getByRole("button", { name: /sign in/i }).click();
  await expect(page.locator(".sidebar-logo h1")).toHaveText(
    "Triple-Hybrid-RAG",
    { timeout: 15_000 },
  );
  await page
    .locator(".tenant-selector-dropdown")
    .selectOption(credentials.tenant_a);
  await page.getByRole("button", { name: "Chat" }).click();
  await expect(
    page.getByRole("heading", { name: "Bidirectional Chat" }),
  ).toBeVisible({ timeout: 15_000 });
  return credentials.tenant_a;
}

test.describe.configure({ mode: "serial" });

test.describe("real chat and agent workflow controls", () => {
  test("streams default chat through the configured local model", async ({
    page,
  }) => {
    test.setTimeout(240_000);
    const runId = Date.now().toString(36);
    const { events, logEvent } = eventLogger("real-chat-events");
    let chatSummary: ReturnType<typeof parseSseTranscript> | null = null;
    await page.route(/\/v1\/chat\/stream(?:\?.*)?$/, async (route) => {
      const response = await route.fetch();
      const text = await response.text();
      chatSummary = parseSseTranscript(text);
      logEvent("chat_stream_response", {
        status: response.status(),
        ok: response.ok(),
        event_types: chatSummary.eventTypes,
        terminal_event: chatSummary.terminalEvent,
        answer_length: chatSummary.answerLength,
        token_length: chatSummary.tokenLength,
        ...(chatSummary.errorReason ? { error_reason: chatSummary.errorReason } : {}),
      });
      await route.fulfill({ response, body: text });
    });
    await loginAndOpenChat(page);

    await page.getByLabel("Thread replay ID").fill(`real-chat-${runId}`);
    await page
      .getByPlaceholder("Ask the Default agent...")
      .fill("Answer with exactly five words about this dashboard smoke test.");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByPlaceholder("Ask the Default agent...")).toBeEnabled(
      { timeout: 240_000 },
    );
    expect(chatSummary, "chat SSE response was captured").toBeTruthy();
    expect(chatSummary?.terminalEvent, JSON.stringify(chatSummary)).toBe("complete");
    expect(
      (chatSummary?.answerLength ?? 0) + (chatSummary?.tokenLength ?? 0),
      JSON.stringify(chatSummary),
    ).toBeGreaterThan(0);
    await expect(page.locator(".config-alert-error")).toHaveCount(0);
    await page
      .getByPlaceholder("Ask the Default agent...")
      .fill("second message after stream");
    await expect(page.getByRole("button", { name: "Send" })).toBeEnabled();
    logEvent("chat_stream_complete", {
      sse_event_count: chatSummary?.eventTypes.length ?? 0,
      terminal_event: chatSummary?.terminalEvent ?? null,
      answer_length: chatSummary?.answerLength ?? 0,
      token_length: chatSummary?.tokenLength ?? 0,
    });

    await test.info().attach("real-chat-events", {
      body: JSON.stringify({ artifactDir, events }, null, 2),
      contentType: "application/json",
    });
  });

  test("discovers registered agent tools with schema and availability", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const { events, logResponse } = eventLogger("real-tools-events");
    await loginAndOpenChat(page);

    const toolsResponsePromise = page.waitForResponse((response) =>
      response.url().includes("/v1/agents/tools"),
    );
    await page.getByRole("button", { name: "Load Available Tools" }).click();
    const toolsBody = await logResponse(
      "tools_registry",
      await toolsResponsePromise,
    );
    expect(
      toolsBody.tools,
      JSON.stringify(toolsBody).slice(0, 800),
    ).toBeTruthy();
    expect(
      Array.isArray(toolsBody.tools),
      JSON.stringify(toolsBody).slice(0, 800),
    ).toBe(true);
    await expect(
      page.getByRole("heading", { name: "Available Tools" }),
    ).toBeVisible({ timeout: 15_000 });

    await test.info().attach("real-tools-events", {
      body: JSON.stringify({ artifactDir, events }, null, 2),
      contentType: "application/json",
    });
  });

  test("exercises workforce submit/status/resume", async ({ page }) => {
    test.setTimeout(240_000);
    const runId = Date.now().toString(36);
    const { events, logResponse } = eventLogger("real-workforce-events");
    await loginAndOpenChat(page);

    await page.getByLabel("Task Type").selectOption("search");
    await page.getByLabel("Task ID").fill(`real-workforce-task-${runId}`);
    await page
      .getByLabel("Job ID", { exact: true })
      .fill(`real-workforce-${runId}`);
    await page
      .getByLabel("Idempotency Key", { exact: true })
      .fill(`real-workforce-key-${runId}`);
    await page
      .locator("#workforce-objective")
      .fill(
        "Use available local tenant tools to summarize the dashboard real-flow smoke request.",
      );
    await page
      .getByLabel("Content")
      .fill("Synthetic dashboard workforce validation payload.");
    const workforceSubmitPromise = page.waitForResponse((response) =>
      response.url().endsWith("/v1/agents/workforce"),
    );
    await page.getByRole("button", { name: "Submit Workforce Task" }).click();
    const workforceSubmitResponse = await workforceSubmitPromise;
    const workforceSubmitBody = await logResponse(
      "workforce_submit",
      workforceSubmitResponse,
    );
    expect(
      workforceSubmitResponse.ok(),
      JSON.stringify(workforceSubmitBody).slice(0, 1_200),
    ).toBe(true);
    await expect(
      page.getByText(new RegExp(`Workforce job real-workforce-${runId} `)),
    ).toBeVisible({ timeout: 120_000 });

    const workforceStatusPromise = page.waitForResponse(
      (response) =>
        response
          .url()
          .includes(`/v1/agents/workforce/real-workforce-${runId}`) &&
        !response.url().endsWith("/resume"),
    );
    await page.getByRole("button", { name: "Check Job Status" }).click();
    const workforceStatusBody = await logResponse(
      "workforce_status",
      await workforceStatusPromise,
    );
    expect(
      workforceStatusBody.job,
      JSON.stringify(workforceStatusBody).slice(0, 1_200),
    ).toBeTruthy();

    const workforceResumePromise = page.waitForResponse((response) =>
      response
        .url()
        .endsWith(`/v1/agents/workforce/real-workforce-${runId}/resume`),
    );
    await page.getByRole("button", { name: "Resume Job" }).click();
    const workforceResumeResponse = await workforceResumePromise;
    const workforceResumeBody = await logResponse(
      "workforce_resume",
      workforceResumeResponse,
    );
    expect(
      workforceResumeResponse.ok(),
      JSON.stringify(workforceResumeBody).slice(0, 1_200),
    ).toBe(true);
    await expect(page.getByLabel("Workforce result count")).toBeVisible({
      timeout: 120_000,
    });

    await test.info().attach("real-workforce-events", {
      body: JSON.stringify({ artifactDir, events }, null, 2),
      contentType: "application/json",
    });
  });

  test("exercises adversarial submit/status/resume with real backend checkpoints", async ({
    page,
  }) => {
    test.setTimeout(380_000);
    const runId = Date.now().toString(36);
    const { events, logResponse, logEvent } = eventLogger(
      "real-adversarial-events",
    );
    await loginAndOpenChat(page);

    await page
      .getByLabel("Adversarial Job ID")
      .fill(`real-adversarial-${runId}`);
    await page
      .getByLabel("Adversarial Idempotency Key")
      .fill(`real-adversarial-key-${runId}`);
    await page
      .getByLabel("Adversarial Query")
      .fill(
        "Challenge the statement: this local dashboard flow has enough evidence after one browser run.",
      );
    const adversarialSubmitRequest = page.waitForRequest((request) =>
      request.url().endsWith("/v1/agents/adversarial"),
    );
    const adversarialSubmitResponse = page.waitForResponse((response) =>
      response.url().endsWith("/v1/agents/adversarial"),
    );
    await page.getByRole("button", { name: "Run Adversarial Flow" }).click();
    const adversarialRequest = await adversarialSubmitRequest;
    logEvent("adversarial_submit_request", {
      method: adversarialRequest.method(),
      url: adversarialRequest.url(),
    });
    const adversarialSubmitBody = await logResponse(
      "adversarial_submit",
      await adversarialSubmitResponse,
    );
    expect(
      (adversarialSubmitBody as { job?: unknown }).job,
      JSON.stringify(adversarialSubmitBody).slice(0, 1_200),
    ).toBeTruthy();
    await expect(
      page.getByText(new RegExp(`Adversarial job real-adversarial-${runId} `)),
    ).toBeVisible({ timeout: 180_000 });
    await expect(page.getByText("Four Phase Trace")).toBeVisible({
      timeout: 60_000,
    });

    const adversarialStatusPromise = page.waitForResponse(
      (response) =>
        response
          .url()
          .includes(`/v1/agents/adversarial/real-adversarial-${runId}`) &&
        !response.url().endsWith("/resume"),
    );
    await page
      .getByRole("button", { name: "Check Adversarial Status" })
      .click();
    const adversarialStatusBody = await logResponse(
      "adversarial_status",
      await adversarialStatusPromise,
    );
    expect(
      adversarialStatusBody.job,
      JSON.stringify(adversarialStatusBody).slice(0, 1_200),
    ).toBeTruthy();

    const adversarialResumePromise = page.waitForResponse((response) =>
      response
        .url()
        .endsWith(`/v1/agents/adversarial/real-adversarial-${runId}/resume`),
    );
    await page.getByRole("button", { name: "Resume Adversarial Job" }).click();
    const adversarialResumeResponse = await adversarialResumePromise;
    const adversarialResumeBody = await logResponse(
      "adversarial_resume",
      adversarialResumeResponse,
    );
    expect(
      adversarialResumeResponse.ok(),
      JSON.stringify(adversarialResumeBody).slice(0, 1_200),
    ).toBe(true);
    await expect(page.getByLabel("Adversarial checkpoint count")).toBeVisible({
      timeout: 180_000,
    });

    await test.info().attach("real-adversarial-events", {
      body: JSON.stringify({ artifactDir, events }, null, 2),
      contentType: "application/json",
    });
  });

  test("exercises autonomous loop submit/status/resume/stop", async ({ page }) => {
    test.setTimeout(300_000);
    const runId = Date.now().toString(36);
    const { events, logResponse } = eventLogger("real-loop-events");
    await loginAndOpenChat(page);

    await page.getByLabel("Loop Collection").fill("general");
    await page.getByLabel("Loop Max Iterations").fill("1");
    await page.getByLabel("Loop Job ID").fill(`real-loop-${runId}`);
    await page.getByLabel("Loop Idempotency Key").fill(`real-loop-key-${runId}`);
    await page
      .getByLabel("Loop Objectives")
      .fill("Produce one concise checkpoint for the dashboard autonomous loop real-flow smoke test.");

    const loopSubmitPromise = page.waitForResponse((response) =>
      response.url().endsWith("/v1/agents/loop"),
    );
    await page.getByRole("button", { name: "Submit Loop" }).click();
    const loopSubmitBody = await logResponse("loop_submit", await loopSubmitPromise);
    expect(
      (loopSubmitBody as { job?: unknown }).job,
      JSON.stringify(loopSubmitBody).slice(0, 1_200),
    ).toBeTruthy();
    await expect(
      page.getByText(new RegExp(`Loop job real-loop-${runId} `)),
    ).toBeVisible({ timeout: 180_000 });

    const loopStatusPromise = page.waitForResponse(
      (response) =>
        response.url().includes(`/v1/agents/loop/real-loop-${runId}`) &&
        !response.url().endsWith("/resume") &&
        !response.url().endsWith("/stop"),
    );
    await page.getByRole("button", { name: "Check Loop Status" }).click();
    const loopStatusBody = await logResponse("loop_status", await loopStatusPromise);
    expect((loopStatusBody as { job?: unknown }).job, JSON.stringify(loopStatusBody).slice(0, 1_200)).toBeTruthy();

    const loopResumePromise = page.waitForResponse((response) =>
      response.url().endsWith(`/v1/agents/loop/real-loop-${runId}/resume`),
    );
    await page.getByRole("button", { name: "Resume Loop" }).click();
    const loopResumeResponse = await loopResumePromise;
    const loopResumeBody = await logResponse("loop_resume", loopResumeResponse);
    expect(loopResumeResponse.ok(), JSON.stringify(loopResumeBody).slice(0, 1_200)).toBe(true);

    const loopStopPromise = page.waitForResponse((response) =>
      response.url().endsWith(`/v1/agents/loop/real-loop-${runId}/stop`),
    );
    await page.getByRole("button", { name: "Stop Loop" }).click();
    const loopStopResponse = await loopStopPromise;
    const loopStopBody = await logResponse("loop_stop", loopStopResponse);
    expect(loopStopResponse.ok(), JSON.stringify(loopStopBody).slice(0, 1_200)).toBe(true);

    await test.info().attach("real-loop-events", {
      body: JSON.stringify({ artifactDir, events }, null, 2),
      contentType: "application/json",
    });
  });

  test("exercises dual-platform discovery and explicit run", async ({ page }) => {
    test.setTimeout(300_000);
    const { events, logResponse } = eventLogger("real-dual-platform-events");
    const platformsResponsePromise = page.waitForResponse((response) =>
      response.url().endsWith("/v1/agents/dual-platform/platforms"),
    );
    await loginAndOpenChat(page);
    const platformsBody = await logResponse(
      "dual_platform_platforms",
      await platformsResponsePromise,
    );
    expect(
      (platformsBody as { enabled?: unknown }).enabled,
      JSON.stringify(platformsBody).slice(0, 1_200),
    ).toBe(true);

    const dualPlatformCard = page
      .locator(".card", { has: page.getByRole("heading", { name: "Dual-platform execution" }) })
      .first();
    await expect(dualPlatformCard).toBeVisible({ timeout: 15_000 });
    await dualPlatformCard
      .locator("input.form-input")
      .first()
      .fill("Compare the dashboard real-flow request across the configured local platforms.");
    const runResponsePromise = page.waitForResponse((response) =>
      response.url().endsWith("/v1/agents/dual-platform/runs"),
    );
    await page.getByRole("button", { name: "Run dual-platform" }).click();
    const runResponse = await runResponsePromise;
    const runBody = await logResponse("dual_platform_run", runResponse);
    expect(runResponse.ok(), JSON.stringify(runBody).slice(0, 1_200)).toBe(true);
    await expect(dualPlatformCard.locator(".ops-redaction-result")).toBeVisible({ timeout: 180_000 });

    await test.info().attach("real-dual-platform-events", {
      body: JSON.stringify({ artifactDir, events }, null, 2),
      contentType: "application/json",
    });
  });

});
