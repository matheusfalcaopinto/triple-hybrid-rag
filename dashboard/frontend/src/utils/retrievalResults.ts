import type { RetrievalResponse, SearchResult } from "../hooks/useApi";

type RecordValue = Record<string, unknown>;

const CHANNELS = ["lexical", "semantic", "graph", "rerank"] as const;

function isRecord(value: unknown): value is RecordValue {
  return value !== null && typeof value === "object";
}

function finiteScore(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function stringField(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function normalizeChannelStatus(value: unknown): SearchResult["channel_status"] {
  if (!isRecord(value)) return undefined;
  const status: SearchResult["channel_status"] = {};
  for (const channel of CHANNELS) {
    const channelValue = value[channel];
    if (
      channelValue === "ok" ||
      channelValue === "disabled" ||
      channelValue === "empty" ||
      channelValue === "failed"
    ) {
      status[channel] = channelValue;
    }
  }
  return Object.keys(status).length > 0 ? status : undefined;
}

export function normalizeSearchResult(value: unknown): SearchResult | null {
  if (!isRecord(value)) return null;
  const scores = isRecord(value.scores) ? value.scores : {};
  const metadata = isRecord(value.metadata) ? value.metadata : {};
  const chunkId = value.chunk_id;
  const documentId = value.document_id;
  const text = value.text;
  if (
    typeof chunkId !== "string" ||
    typeof documentId !== "string" ||
    typeof text !== "string"
  ) {
    return null;
  }

  return {
    chunk_id: chunkId,
    document_id: documentId,
    text,
    parent_id: stringField(value.parent_id),
    occurrence_id: stringField(value.occurrence_id),
    source_channel: stringField(value.source_channel),
    parent_text:
      typeof value.parent_text === "string" ? value.parent_text : undefined,
    lexical_score: finiteScore(scores.lexical ?? value.lexical_score),
    semantic_score: finiteScore(scores.semantic ?? value.semantic_score),
    graph_score: finiteScore(scores.graph ?? value.graph_score),
    rrf_score: finiteScore(scores.rrf ?? value.rrf_score),
    rerank_score: finiteScore(scores.rerank ?? value.rerank_score),
    final_score: finiteScore(scores.final ?? value.final_score),
    channel_status: normalizeChannelStatus(value.channel_status),
    metadata,
  };
}

export function normalizeSearchResults(value: unknown): SearchResult[] {
  if (!Array.isArray(value)) return [];
  return value
    .map(normalizeSearchResult)
    .filter((result): result is SearchResult => result !== null);
}

export function normalizeRetrievalResponse(
  value: RetrievalResponse,
): RetrievalResponse {
  const metadataChannelStatus = isRecord(value.metadata)
    ? normalizeChannelStatus(value.metadata.channel_status)
    : undefined;
  return {
    ...value,
    results: normalizeSearchResults(value.results),
    metadata: isRecord(value.metadata) ? value.metadata : value.metadata,
    channel_status: value.channel_status ?? metadataChannelStatus,
  };
}
