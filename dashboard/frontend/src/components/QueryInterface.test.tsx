import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { QueryInterface } from "./QueryInterface";

vi.mock("../hooks/useApi", () => ({
  useRetrieval: () => ({
    loading: false,
    error: null,
    query: vi.fn(),
    data: {
      results: [
        {
          chunk_id: "chunk-1",
          document_id: "document-1",
          text: "retrieved text",
          lexical_score: 0,
          semantic_score: -0.1,
          graph_score: null,
          rrf_score: 0,
          rerank_score: null,
          final_score: 0,
          channel_status: {
            lexical: "ok",
            semantic: "failed",
            graph: "disabled",
            rerank: "empty",
          },
          metadata: {},
        },
      ],
      total_results: 1,
    },
  }),
}));

vi.mock("./FeedbackControls", () => ({ FeedbackControls: () => null }));

describe("QueryInterface channel statuses", () => {
  it("renders channel status labels alongside raw scores", () => {
    render(<QueryInterface />);

    expect(screen.getByLabelText("Channel statuses")).toBeTruthy();
    expect(screen.getByText("ok")).toBeTruthy();
    expect(screen.getByText("failed")).toBeTruthy();
    expect(screen.getByText("disabled")).toBeTruthy();
    expect(screen.getByText("empty")).toBeTruthy();
    expect(screen.getAllByText("0.0000").length).toBeGreaterThan(0);
    expect(screen.getByText("-0.1000")).toBeTruthy();
  });
});
