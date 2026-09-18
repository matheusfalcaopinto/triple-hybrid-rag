import { useCallback, useState } from "react";

import type { FeedbackResponse } from "../hooks/useApi";
import { useFeedback } from "../hooks/useApi";

interface FeedbackControlsProps {
  traceId?: string | null;
  targetKind: string;
  targetId?: string | null;
  label?: string;
  compact?: boolean;
}

function persistenceLabel(response: FeedbackResponse | null): string | null {
  const persistence = response?.feedback.persistence;
  if (!persistence) return null;
  if (persistence.status === "persisted") return "Feedback persisted";
  if (persistence.status === "deferred")
    return `Feedback recorded; persistence deferred (${persistence.reason})`;
  if (persistence.status === "skipped")
    return `Feedback recorded; persistence skipped (${persistence.reason})`;
  return `Feedback recorded; persistence ${persistence.status}`;
}

export function FeedbackControls({
  traceId,
  targetKind,
  targetId,
  label = "Feedback",
  compact = false,
}: FeedbackControlsProps) {
  const { submitFeedback } = useFeedback();
  const [rating, setRating] = useState<number | null>(null);
  const [comment, setComment] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<FeedbackResponse | null>(null);

  const resolvedTargetId = targetId ?? traceId ?? null;
  const canSubmit = Boolean(resolvedTargetId) && rating !== null && !submitting;

  const handleSubmit = useCallback(async () => {
    setError(null);
    setResponse(null);
    if (!resolvedTargetId) {
      setError("Feedback target is unavailable for this item.");
      return;
    }
    if (rating === null) {
      setError("Choose a rating before submitting feedback.");
      return;
    }
    setSubmitting(true);
    try {
      const nextResponse = await submitFeedback({
        trace_id: traceId ?? undefined,
        target_kind: targetKind,
        target_id: resolvedTargetId,
        rating,
        outcome: rating > 0 ? "helpful" : "not_helpful",
        tags: [targetKind],
        comment: comment.trim(),
      });
      setResponse(nextResponse);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to submit feedback",
      );
    } finally {
      setSubmitting(false);
    }
  }, [comment, rating, resolvedTargetId, submitFeedback, targetKind, traceId]);

  const status = persistenceLabel(response);

  return (
    <div
      aria-label={`${label} controls`}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: compact ? "var(--space-1)" : "var(--space-2)",
        marginTop: compact ? 0 : "var(--space-3)",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "var(--space-2)",
          flexWrap: "wrap",
        }}
      >
        <span
          style={{
            fontSize: "var(--text-xs)",
            color: "var(--color-text-tertiary)",
          }}
        >
          {label}
        </span>
        <button
          type="button"
          className={`btn btn-sm ${rating === 1 ? "btn-primary" : "btn-secondary"}`}
          aria-pressed={rating === 1}
          onClick={() => setRating(1)}
          disabled={!resolvedTargetId || submitting}
        >
          Helpful
        </button>
        <button
          type="button"
          className={`btn btn-sm ${rating === -1 ? "btn-primary" : "btn-secondary"}`}
          aria-pressed={rating === -1}
          onClick={() => setRating(-1)}
          disabled={!resolvedTargetId || submitting}
        >
          Not helpful
        </button>
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          onClick={handleSubmit}
          disabled={!canSubmit}
        >
          {submitting ? "Saving..." : "Submit Feedback"}
        </button>
      </div>
      {!compact && (
        <textarea
          className="form-input"
          rows={2}
          value={comment}
          placeholder="Optional feedback note"
          aria-label={`${label} comment`}
          onChange={(event) => setComment(event.target.value)}
          disabled={!resolvedTargetId || submitting}
        />
      )}
      {!resolvedTargetId && (
        <span
          style={{
            fontSize: "var(--text-xs)",
            color: "var(--color-text-tertiary)",
          }}
        >
          Feedback target unavailable.
        </span>
      )}
      {error && (
        <span
          role="alert"
          style={{ fontSize: "var(--text-xs)", color: "var(--color-error)" }}
        >
          {error}
        </span>
      )}
      {status && (
        <span
          style={{ fontSize: "var(--text-xs)", color: "var(--color-success)" }}
        >
          {status}
        </span>
      )}
    </div>
  );
}
