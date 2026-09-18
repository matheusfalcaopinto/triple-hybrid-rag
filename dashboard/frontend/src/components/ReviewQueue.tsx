import { useCallback, useEffect, useRef, useState } from "react";
import type { ReviewQueueItem } from "../hooks/useApi";
import { fetchApi, useReviewQueue } from "../hooks/useApi";
import { useTenant } from "../context/useTenant";
import { tenantRequestHeaders } from "../hooks/apiUtils";

function confidenceLabel(confidence: number): string {
  return `${Math.round(confidence * 100)}%`;
}

function metadataRecord(item: ReviewQueueItem): Record<string, unknown> {
  return item.metadata && typeof item.metadata === "object"
    ? (item.metadata as Record<string, unknown>)
    : {};
}

function metadataNumber(item: ReviewQueueItem, key: string): number | null {
  const value = metadataRecord(item)[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function metadataString(item: ReviewQueueItem, keys: string[]): string | null {
  const metadata = metadataRecord(item);
  for (const key of keys) {
    const value = metadata[key];
    if (typeof value === "string" && value.trim()) return value;
  }
  return null;
}

function sourceCount(item: ReviewQueueItem): number | null {
  return (
    metadataNumber(item, "source_count") ??
    metadataNumber(item, "independent_source_count")
  );
}

function expectedFingerprint(item: ReviewQueueItem): string | null {
  const record = item as unknown as Record<string, unknown>;
  const topLevel = record.evidence_fingerprint;
  if (typeof topLevel === "string" && topLevel.trim()) return topLevel;
  return metadataString(item, [
    "expected_fingerprint",
    "evidence_fingerprint",
    "candidate_fingerprint",
    "fingerprint",
  ]);
}

function promotionPolicy(item: ReviewQueueItem): string | null {
  return metadataString(item, [
    "promotion_policy",
    "rag_graph_promotion_policy",
    "policy",
  ]);
}

function conflictPolicy(item: ReviewQueueItem): string | null {
  return metadataString(item, ["conflict_policy", "conflict_semantics"]);
}

function evidenceItems(item: ReviewQueueItem): Array<Record<string, unknown>> {
  const evidence = metadataRecord(item).evidence;
  return Array.isArray(evidence)
    ? evidence.filter(
        (entry): entry is Record<string, unknown> =>
          entry !== null && typeof entry === "object",
      )
    : [];
}

function evidenceText(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value : null;
}

function routingExplanation(item: ReviewQueueItem): string {
  const routing = item.metadata.review_routing;
  if (routing && typeof routing === "object" && "explanation" in routing) {
    return String((routing as Record<string, unknown>).explanation);
  }
  return "Awaiting reviewer decision";
}

export function ReviewQueue() {
  const { tenantId, subjectId } = useTenant();
  return <ReviewQueueBody key={JSON.stringify([tenantId, subjectId])} />;
}

function ReviewQueueBody() {
  const { loading, error, getQueue, decide } = useReviewQueue();
  const { tenantId, subjectId } = useTenant();
  const [items, setItems] = useState<ReviewQueueItem[]>([]);
  const [activeFactId, setActiveFactId] = useState<string | null>(null);
  const [reason, setReason] = useState("reviewed source evidence");
  const [overrideReason, setOverrideReason] = useState("");
  const [failedGates, setFailedGates] = useState<string[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [publishing, setPublishing] = useState(false);
  const requestRef = useRef<AbortController | null>(null);

  const activeItem =
    items.find((item) => item.fact_id === activeFactId) ?? items[0] ?? null;

  const beginRequest = useCallback(() => {
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    return controller;
  }, []);

  const loadQueue = useCallback(async () => {
    if (!tenantId) return;
    const controller = beginRequest();
    const response = await getQueue(tenantId, subjectId, controller.signal);
    if (controller.signal.aborted || !response) return;
    setItems(response.candidate_facts);
    setActiveFactId((current) =>
      response.candidate_facts.some((item) => item.fact_id === current)
        ? current
        : (response.candidate_facts[0]?.fact_id ?? null),
    );
  }, [beginRequest, getQueue, subjectId, tenantId]);

  useEffect(() => {
    let active = true;
    void Promise.resolve().then(() => {
      if (active) void loadQueue();
    });
    return () => {
      active = false;
      requestRef.current?.abort();
    };
  }, [loadQueue]);

  const submitDecision = async (
    decision: "approve" | "reject",
    approvalOverrideReason?: string,
  ) => {
    if (!activeItem || activeItem.tenant_id !== tenantId) return;
    const controller = beginRequest();
    const outcome = await decide(
      tenantId,
      subjectId,
      activeItem.fact_id,
      decision,
      reason,
      controller.signal,
      expectedFingerprint(activeItem),
      approvalOverrideReason,
    );
    if (controller.signal.aborted || !outcome) return;
    if (!outcome.ok) {
      if (
        decision === "approve" &&
        outcome.error.status === 409 &&
        outcome.error.reason === "override_required"
      ) {
        setFailedGates(outcome.error.failed_gates);
        setMessage(null);
      }
      return;
    }
    const response = outcome.response;
    setFailedGates([]);
    setOverrideReason("");
    const decisionLabel = decision === "approve" ? "approved" : "rejected";
    setMessage(
      `${response.candidate_fact.fact_id} ${decisionLabel} by ${subjectId}`,
    );
    await loadQueue();
  };

  const publishCandidate = async () => {
    if (!activeItem || activeItem.tenant_id !== tenantId) return;
    const controller = beginRequest();
    setPublishing(true);
    try {
      const fingerprint = expectedFingerprint(activeItem);
      await fetchApi(
        `/v1/ingestion/review/candidate-facts/${encodeURIComponent(activeItem.fact_id)}/promote`,
        {
          method: "POST",
          headers: tenantRequestHeaders(tenantId, subjectId),
          signal: controller.signal,
          body: JSON.stringify({
            reason,
            ...(fingerprint ? { expected_fingerprint: fingerprint } : {}),
          }),
        },
      );
      if (controller.signal.aborted) return;
      setMessage(`${activeItem.fact_id} published to graph by ${subjectId}`);
      await loadQueue();
    } finally {
      if (!controller.signal.aborted) setPublishing(false);
    }
  };

  const activeSourceCount = activeItem ? sourceCount(activeItem) : null;
  const activeEvidence = activeItem ? evidenceItems(activeItem) : [];
  const activeConflictPolicy = activeItem ? conflictPolicy(activeItem) : null;
  const activePromotionPolicy = activeItem ? promotionPolicy(activeItem) : null;

  return (
    <div className="animate-fadeIn">
      <div className="page-header review-queue-header">
        <div>
          <h2>Review Queue</h2>
          <p>
            Human decisions for facts routed between the double-threshold
            confidence bands.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={loadQueue}
          disabled={loading}
        >
          Refresh
        </button>
      </div>

      {(error || message) && (
        <div
          className={`config-alert ${error ? "config-alert-error" : "config-alert-success"}`}
        >
          {error || message}
        </div>
      )}

      <div className="review-queue-layout">
        <section
          className="card review-queue-list"
          aria-label="Candidate facts awaiting review"
        >
          <div className="card-header">
            <div>
              <h3>Queued Facts</h3>
              <p className="review-queue-muted">
                {items.length} item(s) awaiting review
              </p>
            </div>
            {loading && <span className="spinner review-queue-spinner" />}
          </div>
          {items.length === 0 ? (
            <div className="empty-state">
              No review-required facts for this tenant.
            </div>
          ) : (
            <div className="review-queue-items">
              {items.map((item) => (
                <button
                  key={item.fact_id}
                  type="button"
                  className={`review-queue-item ${activeItem?.fact_id === item.fact_id ? "active" : ""}`}
                  onClick={() => {
                    setActiveFactId(item.fact_id);
                    setFailedGates([]);
                    setOverrideReason("");
                    setMessage(null);
                  }}
                >
                  <span className="review-queue-fact">
                    {item.subject} {item.predicate} {item.object_value}
                  </span>
                  <span className="review-queue-meta">
                    <span className="badge badge-warning">{item.status}</span>
                    {sourceCount(item) === 1 && (
                      <span className="badge badge-info">single source</span>
                    )}
                    {sourceCount(item) !== null && (
                      <span>{sourceCount(item)} source(s)</span>
                    )}
                    <span>{confidenceLabel(item.confidence)}</span>
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>

        <section
          className="card review-queue-detail"
          aria-label="Selected candidate details"
        >
          {!activeItem ? (
            <div className="empty-state">
              Select a queued fact to inspect its evidence context.
            </div>
          ) : (
            <>
              <div className="card-header">
                <div>
                  <h3>
                    {activeItem.subject} {activeItem.predicate}{" "}
                    {activeItem.object_value}
                  </h3>
                  <p className="review-queue-muted">{activeItem.fact_id}</p>
                </div>
                <span className="badge badge-info">
                  {confidenceLabel(activeItem.confidence)}
                </span>
              </div>

              <div className="review-queue-detail-grid">
                <div>
                  <span className="review-queue-label">Document</span>
                  <span>{activeItem.document_id}</span>
                </div>
                <div>
                  <span className="review-queue-label">Routing</span>
                  <span>{routingExplanation(activeItem)}</span>
                </div>
                <div>
                  <span className="review-queue-label">Claims</span>
                  <span>
                    {activeItem.claim_ids.length
                      ? activeItem.claim_ids.join(", ")
                      : "No linked claims"}
                  </span>
                </div>
                <div>
                  <span className="review-queue-label">Sources</span>
                  <span>
                    {activeSourceCount ?? "Unknown"}
                    {activeSourceCount === 1 ? " (single source)" : ""}
                  </span>
                </div>
                <div>
                  <span className="review-queue-label">Promotion policy</span>
                  <span>{activePromotionPolicy ?? "Backend default"}</span>
                </div>
                <div>
                  <span className="review-queue-label">Conflict handling</span>
                  <span>{activeConflictPolicy ?? "keep-both preserved"}</span>
                </div>
              </div>

              {activeEvidence.length > 0 && (
                <div
                  className="review-queue-evidence"
                  aria-label="Candidate evidence"
                >
                  <span className="review-queue-label">Evidence</span>
                  {activeEvidence.map((evidence, index) => {
                    const documentId =
                      evidenceText(evidence.document_id) ??
                      evidenceText(evidence.document) ??
                      activeItem.document_id;
                    const occurrenceId = evidenceText(evidence.occurrence_id);
                    const page = evidence.page ?? evidence.page_number;
                    const snippet =
                      evidenceText(evidence.snippet) ??
                      evidenceText(evidence.text_snippet) ??
                      evidenceText(evidence.quote_text);
                    return (
                      <div
                        key={`${documentId}-${occurrenceId ?? index}`}
                        className="review-queue-evidence-item"
                      >
                        <div>
                          <strong>{documentId}</strong>
                          {page !== undefined && page !== null && (
                            <span> · page {String(page)}</span>
                          )}
                          {occurrenceId && (
                            <span> · occurrence {occurrenceId}</span>
                          )}
                        </div>
                        {snippet && <p>{snippet}</p>}
                      </div>
                    );
                  })}
                </div>
              )}

              <label className="form-group review-queue-reason">
                <span className="form-label">Decision Reason</span>
                <textarea
                  className="form-input"
                  value={reason}
                  onChange={(event) => setReason(event.target.value)}
                />
              </label>

              {failedGates.length > 0 && (
                <div className="config-alert config-alert-error" role="alert">
                  <strong>Approval requires an override.</strong>{" "}
                  Failed gate(s): {failedGates.join(", ")}.
                </div>
              )}

              {failedGates.length > 0 && (
                <label className="form-group review-queue-reason">
                  <span className="form-label">Override Reason</span>
                  <textarea
                    className="form-input"
                    aria-label="Override Reason"
                    value={overrideReason}
                    onChange={(event) => setOverrideReason(event.target.value)}
                    placeholder="Explain why this candidate should be approved despite the failed gates"
                  />
                </label>
              )}

              <div className="review-queue-actions">
                {failedGates.length > 0 ? (
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() =>
                      submitDecision("approve", overrideReason.trim())
                    }
                    disabled={loading || !overrideReason.trim()}
                  >
                    Approve with override
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => submitDecision("approve")}
                    disabled={loading}
                  >
                    Approve
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => submitDecision("reject")}
                  disabled={loading}
                >
                  Reject
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => void publishCandidate()}
                  disabled={loading || publishing}
                >
                  {publishing ? "Publishing..." : "Publish"}
                </button>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
