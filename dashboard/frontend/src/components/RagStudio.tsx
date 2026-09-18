import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  mergeHeaders,
  readSseMessages,
  resolveApiUrl,
  tenantRequestHeaders,
} from "../hooks/apiUtils";
import type { RetrievalResponse, SearchResult } from "../hooks/useApi";
import { fetchApi, useRetrieval } from "../hooks/useApi";
import { useTenant } from "../context/useTenant";
import type { Citation, EvidenceItem } from "../types";
import { formatScore } from "../utils/formatScore";
import {
  normalizeRetrievalResponse,
  normalizeSearchResults,
} from "../utils/retrievalResults";
import { CitationPanel } from "./CitationPanel";
import { EvidenceCard } from "./EvidenceCard";
import { FeedbackControls } from "./FeedbackControls";
import { GraphPathSummary } from "./GraphPathSummary";
import { RedactedText } from "./RedactedText";
import { TraceDetailPanel } from "./TraceDetailPanel";

const MAX_EVIDENCE_DISPLAY = 50;

const emptyChannels = { semantic: 0, lexical: 0, graph: 0 };

function ChannelStatusBadges({ result }: { result: SearchResult }) {
  const entries = Object.entries(result.channel_status ?? {}).filter(
    ([, status]) => status,
  );
  if (entries.length === 0) return null;
  return (
    <div className="result-scores" aria-label="Channel statuses">
      {entries.map(([channel, status]) => (
        <div key={channel} className="result-score">
          <span className="result-score-label">{channel}</span>
          <span className="result-score-value">{status}</span>
        </div>
      ))}
    </div>
  );
}

function streamEndpoint(queryText: string): string {
  const params = new URLSearchParams({ query: queryText });
  return `/v1/query/stream?${params.toString()}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object";
}

function parseSsePayload(data: string): Record<string, unknown> {
  try {
    const parsed = JSON.parse(data);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

interface CitationSegment {
  type: "text" | "citation";
  value: string;
}

function parseAnswerCitations(answer: string): CitationSegment[] {
  const regex = /\[c\d+\]/g;
  const segments: CitationSegment[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(answer)) !== null) {
    if (match.index > lastIndex) {
      segments.push({
        type: "text",
        value: answer.slice(lastIndex, match.index),
      });
    }
    segments.push({ type: "citation", value: match[0] });
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < answer.length) {
    segments.push({ type: "text", value: answer.slice(lastIndex) });
  }

  return segments;
}

function verificationBadgeClass(status: string | undefined): string {
  switch (status) {
    case "verified":
      return "badge-success";
    case "verification_failed":
      return "badge-error";
    case "not_run":
      return "badge-warning";
    default:
      return "badge-info";
  }
}

type ExtraEvidenceFields = {
  span_start?: number | null;
  span_end?: number | null;
  created_at?: string | null;
};

function normalizeEvidenceDict(
  raw: Record<string, unknown> | undefined,
): (EvidenceItem & ExtraEvidenceFields)[] {
  if (!raw) return [];
  return Object.entries(raw).map(([key, value]) => {
    if (isRecord(value)) {
      return {
        evidence_id:
          typeof value.evidence_id === "string" ? value.evidence_id : key,
        document_id:
          typeof value.document_id === "string" ? value.document_id : null,
        chunk_id: typeof value.chunk_id === "string" ? value.chunk_id : null,
        quote_text:
          typeof value.quote_text === "string" ? value.quote_text : "",
        weight:
          typeof value.weight === "number"
            ? value.weight
            : typeof value.confidence === "number"
              ? value.confidence
              : undefined,
        span_start:
          typeof value.span_start === "number" ? value.span_start : null,
        span_end: typeof value.span_end === "number" ? value.span_end : null,
        created_at:
          typeof value.created_at === "string" ? value.created_at : null,
      };
    }
    return {
      evidence_id: key,
      quote_text: "",
      weight: 0,
    };
  });
}

function findEvidenceIdForLabel(
  citations: Citation[],
  label: string,
): string | null {
  const citation = citations.find(
    (c) => (c.label ?? c.citation_label) === label,
  );
  if (!citation) return null;
  if (citation.evidence_id) return citation.evidence_id;
  if (citation.evidence_links && citation.evidence_links.length > 0) {
    return citation.evidence_links[0].evidence_id ?? null;
  }
  return null;
}

export function RagStudio() {
  const [query, setQuery] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamedAnswer, setStreamedAnswer] = useState("");
  const [streamError, setStreamError] = useState<string | null>(null);
  const [streamedData, setStreamedData] = useState<RetrievalResponse | null>(
    null,
  );
  const [streamingEnabled, setStreamingEnabled] = useState(true);
  const [showTracePanel, setShowTracePanel] = useState(false);
  const { data, loading, error } = useRetrieval();
  const { tenantId } = useTenant();
  const [showAllEvidence, setShowAllEvidence] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const displayData = streamedData ?? data;
  const results: SearchResult[] = displayData?.results ?? [];
  const busy = loading || streaming;

  // Citation → Evidence interactive linkage
  const [activeCitation, setActiveCitation] = useState<string | null>(null);
  const evidenceRefs = useRef<Map<string, HTMLDivElement | null>>(new Map());
  const displayCitations = displayData?.citations;

  const activeEvidenceId = useMemo(() => {
    if (!activeCitation || !displayCitations) return null;
    return findEvidenceIdForLabel(displayCitations, activeCitation);
  }, [activeCitation, displayCitations]);

  useEffect(() => {
    if (activeEvidenceId) {
      const el = evidenceRefs.current.get(activeEvidenceId);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [activeEvidenceId]);

  const handleCitationClick = useCallback((label: string) => {
    setActiveCitation((prev) => (prev === label ? null : label));
  }, []);

  useEffect(() => {
    fetchApi<{ config: Record<string, { value: unknown }> }>("/config", {
      headers: tenantRequestHeaders(tenantId),
    })
      .then((data) => {
        const cfg = data?.config;
        if (cfg && "rag_answer_streaming_enabled" in cfg) {
          setStreamingEnabled(
            cfg["rag_answer_streaming_enabled"].value === true,
          );
        }
      })
      .catch(() => {
        setStreamingEnabled(true);
      });
  }, [tenantId]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    setStreamedData(null);
    setStreamedAnswer("");
    setStreamError(null);
    setActiveCitation(null);
    setShowTracePanel(false);
    setShowAllEvidence(false);
    abortRef.current?.abort();
    abortRef.current = null;
    setStreaming(false);
  }, [tenantId]);

  const fallbackToRetrieval = useCallback(
    async (queryText: string, message?: string) => {
      setStreaming(false);
      setStreamError(message ?? null);
      try {
        const result = await fetchApi<RetrievalResponse>("/v1/query", {
          method: "POST",
          headers: tenantRequestHeaders(tenantId),
          body: JSON.stringify({ query: queryText, tenant_id: tenantId }),
        });
        if (result) {
          const normalized = normalizeRetrievalResponse(result);
          if (result.answer) {
            setStreamedAnswer(result.answer);
          }
          setStreamedData(normalized);
        }
      } catch (err) {
        setStreamError(
          err instanceof Error ? err.message : "Fallback query failed",
        );
      }
    },
    [tenantId],
  );

  const handleSubmit = useCallback(
    async (event: React.FormEvent) => {
      event.preventDefault();
      const queryText = query.trim();
      if (!queryText) return;

      setStreamedAnswer("");
      setStreamError(null);
      setStreamedData(null);
      setActiveCitation(null);
      setShowAllEvidence(false);
      setShowTracePanel(false);
      abortRef.current?.abort();

      if (!streamingEnabled) {
        setStreaming(false);
        try {
          const result = await fetchApi<
            RetrievalResponse & { answer?: string }
          >("/v1/query", {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify({ query: queryText, tenant_id: tenantId }),
          });
          if (result) {
            const normalized = normalizeRetrievalResponse(result);
            if (result.answer) {
              setStreamedAnswer(result.answer);
            }
            setStreamedData(normalized);
          }
        } catch (err) {
          setStreamError(err instanceof Error ? err.message : "Query failed");
        }
        return;
      }

      setStreaming(true);
      let receivedToken = false;
      let completed = false;
      let discardPartial = false;
      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const response = await fetch(resolveApiUrl(streamEndpoint(queryText)), {
          method: "GET",
          credentials: "include",
          headers: mergeHeaders(
            { Accept: "text/event-stream" },
            tenantRequestHeaders(tenantId),
          ),
          signal: controller.signal,
        });
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }

        await readSseMessages(response, ({ event, data }) => {
          const payload = parseSsePayload(data);
          if (event === "token") {
            const token = payload.token;
            if (typeof token !== "string") return;
            receivedToken = true;
            setStreamedAnswer((previous) => `${previous}${token}`);
            return;
          }
          if (event === "complete") {
            completed = true;
            const answer = payload.answer;
            const streamMetadata = isRecord(payload.stream_metadata)
              ? payload.stream_metadata
              : {};
            const replaceProvisional =
              streamMetadata.replace_provisional === true;
            if (typeof answer === "string" && (answer || replaceProvisional)) {
              setStreamedAnswer(answer);
            }
            setStreamedData(
              normalizeRetrievalResponse({
                ...(payload as Partial<RetrievalResponse>),
                query:
                  typeof payload.query === "string" ? payload.query : queryText,
                results: normalizeSearchResults(payload.results),
                total_results:
                  typeof payload.total_results === "number"
                    ? payload.total_results
                    : 0,
                channels:
                  payload.channels && typeof payload.channels === "object"
                    ? (payload.channels as RetrievalResponse["channels"])
                    : emptyChannels,
              } as RetrievalResponse),
            );
            return;
          }
          if (event === "error") {
            discardPartial = payload.discard_partial === true;
            if (discardPartial) {
              setStreamedAnswer("");
            }
            const reason =
              typeof payload.reason === "string"
                ? payload.reason
                : "Streaming stopped before completion";
            throw new Error(reason);
          }
        });
      } catch (err) {
        if (controller.signal.aborted) return;
        const reason = err instanceof Error ? err.message : undefined;
        if (discardPartial) {
          setStreamedAnswer("");
        }
        if (!completed && !receivedToken && !discardPartial) {
          await fallbackToRetrieval(
            queryText,
            reason ? `Streaming unavailable: ${reason}` : undefined,
          );
          return;
        }
        if (!completed) {
          setStreamError(
            reason
              ? `Streaming stopped: ${reason}`
              : "Streaming stopped before completion",
          );
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
        setStreaming(false);
      }
    },
    [fallbackToRetrieval, query, streamingEnabled, tenantId],
  );

  return (
    <div className="animate-fadeIn">
      <div className="page-header">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "var(--space-3)",
          }}
        >
          <h2>RAG Studio</h2>
          <span
            className={`badge ${streamingEnabled ? "badge-success" : "badge-warning"}`}
          >
            Streaming: {streamingEnabled ? "ON" : "OFF"}
          </span>
        </div>
        <p>
          Advanced RAG pipeline
          {streamingEnabled ? " with real-time streaming" : ""}
        </p>
      </div>

      <form onSubmit={handleSubmit}>
        <div className="query-input-container">
          <input
            type="text"
            className="form-input query-input"
            placeholder="Enter your query..."
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
          <button
            type="submit"
            className="btn btn-primary"
            disabled={busy || !query.trim()}
          >
            {busy ? (
              <>
                <span className="spinner" style={{ width: 16, height: 16 }} />
                {streaming ? "Streaming..." : "Searching..."}
              </>
            ) : (
              <>
                <svg
                  width="20"
                  height="20"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <title>Search</title>
                  <circle cx="11" cy="11" r="8" />
                  <line x1="21" y1="21" x2="16.65" y2="16.65" />
                </svg>
                Search
              </>
            )}
          </button>
        </div>
      </form>

      {(error || streamError) && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.1)",
            padding: "var(--space-4)",
            borderRadius: "var(--radius-lg)",
            color: "var(--color-error)",
            marginBottom: "var(--space-6)",
          }}
        >
          Error: <RedactedText text={error || streamError || ""} />
        </div>
      )}

      {(streamedAnswer || streaming) && (
        <div className="card" style={{ marginBottom: "var(--space-6)" }}>
          <div className="card-header">
            <div>
              <h3>Streaming Answer</h3>
              <p style={{ fontSize: "var(--text-sm)" }}>
                {streaming
                  ? "Answer tokens are arriving live."
                  : "Streaming answer complete."}
              </p>
            </div>
            <span
              className={`badge ${streaming ? "badge-info" : "badge-success"}`}
            >
              {streaming ? "Streaming" : "Complete"}
            </span>
          </div>
          <div className="result-text" aria-live="polite">
            <RedactedText
              text={streamedAnswer || "Waiting for the first token..."}
            />
          </div>
        </div>
      )}

      {displayData && displayData.generation_status === "not_run" && (
        <div className="card" style={{ marginBottom: "var(--space-6)" }}>
          <div className="card-header">
            <div>
              <h3>Answer Generation</h3>
              <p style={{ fontSize: "var(--text-sm)" }}>
                Answer generation was not run
                {displayData.answer_status === "retrieval_only"
                  ? " (no LLM provider configured)"
                  : ""}
                . Showing retrieval results only.
              </p>
            </div>
            <span className="badge badge-warning">Generation not run</span>
          </div>
        </div>
      )}

      {displayData &&
        displayData.generation_status !== "not_run" &&
        displayData.generation_status != null && (
          <div className="card" style={{ marginBottom: "var(--space-6)" }}>
            <div className="card-header">
              <div>
                <h3>Answer Generation</h3>
                <p style={{ fontSize: "var(--text-sm)" }}>
                  {displayData.answer_status === "generated"
                    ? "A generated answer was produced."
                    : displayData.verification_status === "verified"
                      ? "Answer was verified."
                      : `Status: ${displayData.answer_status ?? displayData.generation_status}`}
                </p>
              </div>
              <div
                style={{
                  display: "flex",
                  gap: "var(--space-2)",
                  alignItems: "center",
                }}
              >
                <span
                  className={`badge ${displayData.answer_status === "generated" ? "badge-success" : "badge-info"}`}
                >
                  {displayData.generation_status === "generated"
                    ? "Generated"
                    : displayData.generation_status}
                </span>
                {displayData.verification_status && (
                  <span
                    className={`badge ${verificationBadgeClass(displayData.verification_status)}`}
                  >
                    {displayData.verification_status}
                  </span>
                )}
              </div>
            </div>
            {(() => {
              const answerBody = streamedAnswer || displayData.answer || "";
              if (!answerBody) return null;
              const segments = parseAnswerCitations(answerBody);
              if (segments.length === 0) {
                return (
                  <div className="result-text">
                    <RedactedText text={answerBody} />
                  </div>
                );
              }
              return (
                <div className="result-text">
                  {segments.map((segment, idx) =>
                    segment.type === "citation" ? (
                      <span
                        key={`seg-${idx}`}
                        className="badge badge-purple"
                        role="button"
                        tabIndex={0}
                        style={{
                          cursor: "pointer",
                          margin: "0 var(--space-1)",
                          transition: "var(--transition-fast)",
                        }}
                        title={`Citation ${segment.value}`}
                        data-citation={segment.value}
                        onClick={() =>
                          handleCitationClick(
                            segment.value
                              .replaceAll("[", "")
                              .replaceAll("]", ""),
                          )
                        }
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            handleCitationClick(
                              segment.value
                                .replaceAll("[", "")
                                .replaceAll("]", ""),
                            );
                          }
                        }}
                      >
                        <RedactedText text={segment.value} />
                      </span>
                    ) : (
                      <RedactedText key={`seg-${idx}`} text={segment.value} />
                    ),
                  )}
                </div>
              );
            })()}
            {displayData.answer_provider != null &&
              (() => {
                const provider = displayData.answer_provider;
                const providerLabel =
                  typeof provider.provider_name === "string" &&
                  provider.provider_name
                    ? provider.provider_name
                    : typeof provider.provider_type === "string" &&
                        provider.provider_type
                      ? provider.provider_type
                      : null;
                const modelLabel =
                  typeof provider.model === "string" && provider.model
                    ? provider.model
                    : null;
                if (!providerLabel && !modelLabel) return null;
                return (
                  <div
                    style={{
                      marginTop: "var(--space-4)",
                      paddingTop: "var(--space-3)",
                      borderTop: "1px solid var(--color-border)",
                      fontSize: "var(--text-xs)",
                      color: "var(--color-text-tertiary)",
                    }}
                  >
                    Generated by{" "}
                    <RedactedText
                      text={[providerLabel, modelLabel]
                        .filter(Boolean)
                        .join("/")}
                    />
                  </div>
                );
              })()}
            {displayData.trace_id && (
              <FeedbackControls
                traceId={displayData.trace_id}
                targetKind="answer"
                targetId={displayData.trace_id}
                label="Answer feedback"
              />
            )}
            {displayData.citations && displayData.citations.length > 0 && (
              <div
                style={{
                  marginTop: "var(--space-4)",
                  paddingTop: "var(--space-3)",
                  borderTop: "1px solid var(--color-border)",
                }}
              >
                <CitationPanel
                  citations={displayData.citations}
                  citedLabels={displayData.cited_labels ?? []}
                  activeCitation={activeCitation ?? undefined}
                  onCitationClick={handleCitationClick}
                />
              </div>
            )}
          </div>
        )}

      {displayData && (
        <GraphPathSummary
          graphPaths={displayData.graph_paths ?? []}
          graphDisabled={
            displayData.metadata?.graph_enabled === false &&
            (displayData.graph_paths?.length ?? 0) === 0
          }
        />
      )}

      {displayData && (
        <div>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "var(--space-4)",
            }}
          >
            <h3>Results ({displayData.total_results})</h3>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "var(--space-3)",
              }}
            >
              {displayData.query_plan != null && (
                <span className="badge badge-info">Query Plan Available</span>
              )}
              {displayData.trace_id && (
                <>
                  <code
                    style={{
                      fontSize: "var(--text-xs)",
                      color: "var(--color-text-tertiary)",
                    }}
                  >
                    <RedactedText text={displayData.trace_id.slice(0, 8)} />
                    ...
                  </code>
                  <button
                    type="button"
                    onClick={() => setShowTracePanel(true)}
                    style={{
                      fontSize: "var(--text-xs)",
                      padding: "var(--space-1) var(--space-3)",
                      background: "var(--color-bg-tertiary)",
                      color: "var(--color-accent-primary)",
                      border: "1px solid var(--color-border)",
                      borderRadius: "var(--radius-md)",
                      cursor: "pointer",
                      transition: "var(--transition-fast)",
                    }}
                  >
                    View Trace
                  </button>
                </>
              )}
            </div>
          </div>

          {results.length === 0 ? (
            <div className="empty-state">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <title>No results</title>
                <circle cx="11" cy="11" r="8" />
                <line x1="21" y1="21" x2="16.65" y2="16.65" />
              </svg>
              <p>No results found for your query.</p>
            </div>
          ) : (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "var(--space-4)",
              }}
            >
              {results.map((result, index) => (
                <div key={result.chunk_id} className="result-card">
                  <div className="result-header">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "var(--space-3)",
                      }}
                    >
                      <span
                        style={{
                          width: 28,
                          height: 28,
                          background: "var(--color-accent-gradient)",
                          borderRadius: "var(--radius-full)",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          fontSize: "var(--text-sm)",
                          fontWeight: 600,
                          color: "white",
                        }}
                      >
                        {index + 1}
                      </span>
                      <span
                        style={{
                          fontSize: "var(--text-sm)",
                          color: "var(--color-text-tertiary)",
                        }}
                      >
                        Doc:{" "}
                        <RedactedText text={result.document_id.slice(0, 8)} />
                        ...
                      </span>
                    </div>
                    <div className="result-scores">
                      <div className="result-score">
                        <span className="result-score-label">Final</span>
                        <span
                          className="result-score-value"
                          style={{ color: "var(--color-success)" }}
                        >
                          {formatScore(result.final_score)}
                        </span>
                      </div>
                      <div className="result-score">
                        <span className="result-score-label">RRF</span>
                        <span className="result-score-value">
                          {formatScore(result.rrf_score)}
                        </span>
                      </div>
                      <div className="result-score">
                        <span className="result-score-label">Lexical</span>
                        <span className="result-score-value">
                          {formatScore(result.lexical_score)}
                        </span>
                      </div>
                      <div className="result-score">
                        <span className="result-score-label">Semantic</span>
                        <span className="result-score-value">
                          {formatScore(result.semantic_score)}
                        </span>
                      </div>
                      <div className="result-score">
                        <span className="result-score-label">Graph</span>
                        <span className="result-score-value">
                          {formatScore(result.graph_score)}
                        </span>
                      </div>
                      <div className="result-score">
                        <span className="result-score-label">Rerank</span>
                        <span className="result-score-value">
                          {formatScore(result.rerank_score)}
                        </span>
                      </div>
                    </div>
                    <ChannelStatusBadges result={result} />
                  </div>
                  <div className="result-text">
                    <RedactedText text={result.text} />
                  </div>
                  <FeedbackControls
                    traceId={displayData.trace_id}
                    targetKind="result"
                    targetId={result.chunk_id}
                    label={`Result ${index + 1} feedback`}
                  />
                  {result.parent_text && result.parent_text !== result.text && (
                    <details style={{ marginTop: "var(--space-3)" }}>
                      <summary
                        style={{
                          cursor: "pointer",
                          fontSize: "var(--text-sm)",
                          color: "var(--color-accent-primary)",
                        }}
                      >
                        Show parent context
                      </summary>
                      <div
                        style={{
                          marginTop: "var(--space-2)",
                          padding: "var(--space-3)",
                          background: "var(--color-bg-secondary)",
                          borderRadius: "var(--radius-md)",
                          fontSize: "var(--text-sm)",
                          color: "var(--color-text-tertiary)",
                          whiteSpace: "pre-wrap",
                        }}
                      >
                        <RedactedText text={result.parent_text} />
                      </div>
                    </details>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {displayData && displayData.evidence != null && (
        <>
          {(() => {
            const evidenceList = normalizeEvidenceDict(displayData.evidence);
            if (evidenceList.length === 0) return null;
            const visibleEvidence = showAllEvidence
              ? evidenceList
              : evidenceList.slice(0, MAX_EVIDENCE_DISPLAY);
            const hasMore = evidenceList.length > MAX_EVIDENCE_DISPLAY;
            return (
              <div style={{ marginTop: "var(--space-8)" }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    marginBottom: "var(--space-4)",
                  }}
                >
                  <h3>
                    Evidence ({visibleEvidence.length}
                    {hasMore ? ` of ${evidenceList.length}` : ""})
                  </h3>
                  {hasMore && (
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary"
                      onClick={() =>
                        setShowAllEvidence((previous) => !previous)
                      }
                    >
                      {showAllEvidence
                        ? "Show less"
                        : `Show all ${evidenceList.length}`}
                    </button>
                  )}
                </div>
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: "var(--space-4)",
                  }}
                >
                  {visibleEvidence.map((evidence, idx) => {
                    const eid = evidence.evidence_id ?? "";
                    const isHighlighted = activeEvidenceId === eid;
                    return (
                      <div
                        key={eid || `ev-${idx}`}
                        ref={(el) => {
                          evidenceRefs.current.set(eid, el);
                        }}
                      >
                        <EvidenceCard
                          evidence={evidence}
                          highlighted={isHighlighted}
                          onClick={() => {
                            setActiveCitation(null);
                          }}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })()}
        </>
      )}

      {!displayData && !busy && (
        <div className="empty-state">
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
          >
            <title>Query prompt</title>
            <circle cx="11" cy="11" r="8" />
            <line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          <p>Enter a query to search your documents</p>
        </div>
      )}
      {showTracePanel && displayData?.trace_id && (
        <TraceDetailPanel
          traceId={displayData.trace_id}
          tenantId={tenantId}
          onClose={() => setShowTracePanel(false)}
        />
      )}
    </div>
  );
}
