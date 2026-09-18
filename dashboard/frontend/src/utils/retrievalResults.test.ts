import { describe, expect, it } from "vitest";

import {
  normalizeRetrievalResponse,
  normalizeSearchResult,
} from "./retrievalResults";

describe("retrieval result normalization", () => {
  it("preserves nested scores, provenance fields, zero and negative values", () => {
    const result = normalizeSearchResult({
      chunk_id: "chunk-1",
      document_id: "doc-1",
      parent_id: "parent-1",
      occurrence_id: "occ-1",
      source_channel: "semantic",
      text: "answer evidence",
      scores: {
        final: -3.6126,
        rrf: 0,
        lexical: 0.1,
        semantic: 0.0924,
        graph: -0.5,
        rerank: 0,
      },
      metadata: { source_uri: "file://doc.md" },
      channel_status: {
        lexical: "ok",
        semantic: "ok",
        graph: "empty",
        rerank: "ok",
      },
    });

    expect(result).toMatchObject({
      chunk_id: "chunk-1",
      parent_id: "parent-1",
      occurrence_id: "occ-1",
      source_channel: "semantic",
      final_score: -3.6126,
      rrf_score: 0,
      lexical_score: 0.1,
      semantic_score: 0.0924,
      graph_score: -0.5,
      rerank_score: 0,
      metadata: { source_uri: "file://doc.md" },
      channel_status: {
        lexical: "ok",
        semantic: "ok",
        graph: "empty",
        rerank: "ok",
      },
    });
  });

  it("keeps missing scores as null and supports legacy flat score fields", () => {
    const result = normalizeSearchResult({
      chunk_id: "chunk-legacy",
      document_id: "doc-legacy",
      text: "legacy evidence",
      final_score: 0,
      lexical_score: -1,
    });

    expect(result?.final_score).toBe(0);
    expect(result?.lexical_score).toBe(-1);
    expect(result?.semantic_score).toBeNull();
    expect(result?.graph_score).toBeNull();
    expect(result?.rrf_score).toBeNull();
    expect(result?.rerank_score).toBeNull();
  });

  it("promotes metadata channel_status to the normalized response", () => {
    const response = normalizeRetrievalResponse({
      query: "q",
      results: [],
      total_results: 0,
      metadata: {
        channel_status: {
          lexical: "disabled",
          semantic: "empty",
          graph: "failed",
          rerank: "ok",
        },
      },
    });

    expect(response.channel_status).toEqual({
      lexical: "disabled",
      semantic: "empty",
      graph: "failed",
      rerank: "ok",
    });
  });
});
