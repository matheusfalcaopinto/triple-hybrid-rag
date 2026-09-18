/**
 * API Hooks for Triple-Hybrid-RAG Dashboard
 */

import { useCallback, useEffect, useRef, useState } from "react";

import { useTenant } from "../context/useTenant";
import type {
  AdminModelConfig,
  AdminModelValidation,
  Citation,
  Claim,
  ClaimChain,
  ClaimChainsResponse,
  ClaimEvidenceResponse,
  ClaimsResponse,
  ConfigAuditRecord,
  EvidenceLink,
  GraphPath,
  LlmProfileCreatePayload,
  LlmProfileListResponse,
  LlmProfileReadinessResponse,
  LlmProfileUpdatePayload,
  LlmProviderProfile,
  ProviderKind,
  ReviewQueueItem,
} from "../types";
import { normalizeRetrievalResponse } from "../utils/retrievalResults";

import {
  API_BASE,
  mergeHeaders,
  readJsonResponse,
  resolveApiUrl,
  tenantRequestHeaders,
} from "./apiUtils";

export type {
  AdminModelConfig,
  AdminModelValidation,
  ConfigAuditRecord,
  ReviewQueueItem,
} from "../types";

// ═══════════════════════════════════════════════════════════════════════════════
// TYPES
// ═══════════════════════════════════════════════════════════════════════════════

export interface IngestionStage {
  name: string;
  status: "pending" | "running" | "completed" | "failed";
  items_processed: number;
  error?: string;
}

export interface IngestionJob {
  job_id: string;
  status: "pending" | "processing" | "completed" | "failed";
  file_name: string;
  file_type: string;
  progress: number;
  stages: IngestionStage[];
  result?: {
    document_id?: string;
    file_type?: string;
    pages?: number;
    pages_ocr?: number;
    parent_chunks?: number;
    child_chunks?: number;
    chunks?: number;
    entities?: number;
    relations?: number;
    relations_extracted?: number;
    candidate_facts?: number;
    candidate_facts_total?: number;
    published_relations?: number;
    files?: number;
    source_files?: number;
    symbols?: number;
    feed_items?: number;
    items?: number;
    documents?: number;
    table_count?: number;
    table_extraction?: Record<string, unknown>;
    metadata?: Record<string, unknown>;
    ingestion_result?: Record<string, unknown>;
    warnings?: string[];
  };
  error?: string;
  created_at: string;
  updated_at: string;
  entity_extraction_status?: string | null;
  entity_extraction_result?: {
    entities: number;
    mentions: number;
    relations: number;
    relations_extracted?: number;
    candidate_facts?: number;
    candidate_facts_inserted?: number;
    candidate_facts_total?: number;
    candidate_facts_pending?: number;
    published_relations?: number;
    status: string;
    fallback: boolean;
    provider: string;
    extractor_id?: string;
    model_id?: string;
    warnings?: string[];
  } | null;
  entity_extraction_error?: string | null;
}

export interface AdvancedIngestionCapability {
  enabled: boolean;
  reason?: string | null;
}

export interface IngestionCapabilities {
  code_aware?: AdvancedIngestionCapability;
  code_aware_ingestion?: AdvancedIngestionCapability;
  feed_ingestion?: AdvancedIngestionCapability;
  feeds?: AdvancedIngestionCapability;
}

export interface AdvancedIngestionResponse {
  job_id: string;
  job?: IngestionJob;
  status?: string;
  message?: string;
  result?: Record<string, unknown>;
  summary?: Record<string, unknown>;
  state?: Record<string, unknown>;
}

export interface FeedIngestionPayload {
  url: string;
  collection?: string;
  config?: Record<string, unknown>;
}

function apiErrorMessage(
  body: Record<string, unknown>,
  fallback: string,
): string {
  if (typeof body.detail === "string") return body.detail;
  if (body.detail && typeof body.detail === "object") {
    const detail = body.detail as Record<string, unknown>;
    const reason =
      typeof detail.reason === "string" ? detail.reason : undefined;
    const error = typeof detail.error === "string" ? detail.error : undefined;
    const message =
      typeof detail.message === "string" ? detail.message : undefined;
    const specific = [reason, error || message].filter(Boolean).join(": ");
    if (specific) return specific;
    try {
      return JSON.stringify(detail);
    } catch {
      return fallback;
    }
  }
  if (typeof body.error === "string") return body.error;
  if (typeof body.message === "string") return body.message;
  return fallback;
}

export interface SearchResult {
  chunk_id: string;
  document_id: string;
  text: string;
  parent_id?: string;
  occurrence_id?: string;
  source_channel?: string;
  parent_text?: string;
  lexical_score: number | null;
  semantic_score: number | null;
  graph_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  final_score: number | null;
  channel_status?: Partial<
    Record<
      "lexical" | "semantic" | "graph" | "rerank",
      "ok" | "disabled" | "empty" | "failed"
    >
  >;
  metadata: Record<string, unknown>;
}

export interface RetrievalResponse {
  query: string;
  results: SearchResult[];
  total_results: number;
  channels?: {
    semantic: number;
    lexical: number;
    graph: number;
  };
  channel_status?: Partial<
    Record<
      "lexical" | "semantic" | "graph" | "rerank",
      "ok" | "disabled" | "empty" | "failed"
    >
  >;
  query_plan?: unknown;
  generation_status?: string;
  answer_status?: string;
  verification_status?: string;
  api_version?: string;
  trace_id?: string;
  answer?: string;
  answer_provider?: Record<string, unknown>;
  evidence?: Record<string, unknown>;
  citations?: Citation[];
  cited_labels?: string[];
  source_spans?: Record<string, unknown>;
  rerank_scores?: Array<{
    chunk_id: string;
    score: number | null;
    final_score: number;
  }>;
  graph_paths?: GraphPath[];
  refusal_status?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
}

export interface FeedbackRequest {
  trace_id?: string;
  target_kind?: string;
  target_id?: string;
  rating?: number;
  outcome?: string;
  tags?: string[];
  comment?: string;
}

export interface FeedbackResponse {
  api_version: string;
  feedback: {
    feedback_id: string;
    tenant_id: string;
    trace_id?: string | null;
    subject: string;
    target_kind: string;
    target_id?: string | null;
    rating?: number | null;
    outcome?: string | null;
    comment?: string | null;
    persistence: {
      status: string;
      target: string;
      reason: string;
      error_type?: string;
    };
  };
}

export interface DatabaseStats {
  documents: number;
  parent_chunks: number;
  child_chunks: number;
  entities: number;
  relations: number;
  candidate_facts: number;
  error?: string;
}

export interface Document {
  id: string;
  tenant_id: string;
  file_name: string;
  collection: string;
  title: string;
  status: string;
  chunk_count: number;
  created_at: string;
  has_file?: boolean;
  download_url?: string;
}

export interface Entity {
  id: string;
  name: string;
  entity_type: string;
  mention_count: number;
}

export interface ChunkDetail {
  id: string;
  parent_id?: string;
  index: number;
  text: string;
  token_count: number;
  page?: number;
  modality?: string;
  has_image?: boolean;
}

export interface ParentChunkDetail {
  id: string;
  index: number;
  text: string;
  token_count: number;
  page_start?: number;
  section_heading?: string;
}

export interface EntityMention {
  chunk_id: string;
  start_char?: number;
  end_char?: number;
  confidence?: number;
}

export interface EntityDetail {
  id: string;
  name: string;
  entity_type: string;
  mentions: EntityMention[];
}

export interface RelationDetail {
  id: string;
  source: {
    id: string;
    name: string;
    type: string;
  };
  target: {
    id: string;
    name: string;
    type: string;
  };
  relation_type: string;
  confidence?: number;
}

export interface DocumentDetails {
  document: {
    id: string;
    tenant_id: string;
    file_name: string;
    collection: string;
    title: string;
    status: string;
    created_at: string;
  };
  parent_chunks: ParentChunkDetail[];
  child_chunks: ChunkDetail[];
  entities: EntityDetail[];
  relations: RelationDetail[];
  stats: {
    parent_chunks: number;
    child_chunks: number;
    entities: number;
    relations: number;
  };
}

export interface ConfigItem {
  value: unknown;
  category: string;
  type: string;
  description: string;
  min?: number;
  max?: number;
  options?: { value: string; label: string }[];
  mutable?: boolean;
  secret?: boolean;
  default?: unknown;
}

export interface MetricsResponse {
  database: DatabaseStats;
  config: {
    rag_enabled: boolean;
    lexical_enabled: boolean;
    semantic_enabled: boolean;
    graph_enabled: boolean;
    rerank_enabled: boolean;
    hyde_enabled: boolean;
    query_expansion_enabled: boolean;
    diversity_enabled: boolean;
    ocr_enabled: boolean;
    ocr_mode: string;
    obsidian_ingestion_enabled: boolean;
  };
  ingestion_jobs: {
    total: number;
    pending: number;
    processing: number;
    completed: number;
    failed: number;
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// GENERIC FETCH HOOK
// ═══════════════════════════════════════════════════════════════════════════════

interface UseFetchState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
}

class ApiHttpError extends Error {
  status: number;
  body: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    body: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
    this.body = body;
  }
}

export async function fetchApi<T>(
  endpoint: string,
  options: RequestInit = {},
): Promise<T> {
  const bodyIsFormData = options.body instanceof FormData;
  const response = await fetch(resolveApiUrl(endpoint), {
    ...options,
    credentials: options.credentials ?? "include",
    headers: mergeHeaders(
      bodyIsFormData ? undefined : { "Content-Type": "application/json" },
      options.headers,
    ),
  });

  if (!response.ok) {
    const errorData =
      (await readJsonResponse<Record<string, unknown>>(response).catch(
        () => undefined,
      )) ?? {};
    throw new ApiHttpError(
      apiErrorMessage(errorData, `HTTP ${response.status}`),
      response.status,
      errorData,
    );
  }

  return (await readJsonResponse<T>(response)) as T;
}

function normalizeAdvancedIngestionResponse(
  body: Record<string, unknown>,
  fallbackMessage: string,
): AdvancedIngestionResponse {
  const nestedJob =
    body.job && typeof body.job === "object"
      ? (body.job as Partial<IngestionJob>)
      : null;
  const jobId =
    typeof body.job_id === "string" ? body.job_id : nestedJob?.job_id;
  if (!jobId) {
    throw new Error(fallbackMessage);
  }
  return { ...body, job_id: jobId } as unknown as AdvancedIngestionResponse;
}

// ═══════════════════════════════════════════════════════════════════════════════
// INGESTION HOOKS
// ═══════════════════════════════════════════════════════════════════════════════

export function useIngestion() {
  const [uploading, setUploading] = useState(false);
  const [advancedSubmitting, setAdvancedSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [advancedError, setAdvancedError] = useState<string | null>(null);
  const { tenantId, subjectId } = useTenant();
  const ingestionScopeRef = useRef({
    tenantId,
    subjectId,
    generation: 0,
    mounted: true,
  });

  useEffect(() => {
    const previous = ingestionScopeRef.current;
    const scopeChanged =
      previous.tenantId !== tenantId || previous.subjectId !== subjectId;
    ingestionScopeRef.current = {
      tenantId,
      subjectId,
      generation: scopeChanged ? previous.generation + 1 : previous.generation,
      mounted: true,
    };
    if (scopeChanged) {
      setAdvancedSubmitting(false);
      setAdvancedError(null);
    }
    return () => {
      ingestionScopeRef.current = {
        ...ingestionScopeRef.current,
        generation: ingestionScopeRef.current.generation + 1,
        mounted: false,
      };
    };
  }, [subjectId, tenantId]);

  const currentScope = useCallback(
    () => ({
      tenantId,
      subjectId,
      generation: ingestionScopeRef.current.generation,
    }),
    [subjectId, tenantId],
  );

  const isCurrentScope = useCallback(
    (scope: { tenantId: string; subjectId: string; generation: number }) => {
      const current = ingestionScopeRef.current;
      return (
        current.mounted &&
        current.tenantId === scope.tenantId &&
        current.subjectId === scope.subjectId &&
        current.generation === scope.generation
      );
    },
    [],
  );

  const uploadFile = useCallback(
    async (file: File): Promise<{ job_id: string } | null> => {
      setUploading(true);
      setError(null);

      try {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(`${API_BASE}/ingest/upload`, {
          method: "POST",
          credentials: "include",
          headers: tenantRequestHeaders(tenantId),
          body: formData,
        });

        if (!response.ok) {
          const errorData =
            (await readJsonResponse<Record<string, unknown>>(response).catch(
              () => undefined,
            )) ?? {};
          throw new Error(
            apiErrorMessage(errorData, `Upload failed: ${response.status}`),
          );
        }

        return (await readJsonResponse<{ job_id: string }>(response)) ?? null;
      } catch (err) {
        const message = err instanceof Error ? err.message : "Upload failed";
        setError(message);
        return null;
      } finally {
        setUploading(false);
      }
    },
    [tenantId],
  );

  const getIngestionCapabilities =
    useCallback(async (): Promise<IngestionCapabilities | null> => {
      try {
        return await fetchApi<IngestionCapabilities>(
          "/v1/ingestion/capabilities",
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch {
        return null;
      }
    }, [tenantId]);

  const ingestCodeBundle = useCallback(
    async (
      file: File,
      collection: string,
    ): Promise<AdvancedIngestionResponse | null> => {
      setAdvancedSubmitting(true);
      setAdvancedError(null);
      try {
        const formData = new FormData();
        formData.append("file", file);
        formData.append("collection", collection);

        const response = await fetch(resolveApiUrl("/v1/ingestion/code"), {
          method: "POST",
          credentials: "include",
          headers: tenantRequestHeaders(tenantId),
          body: formData,
        });
        const body =
          (await readJsonResponse<Record<string, unknown>>(response).catch(
            () => undefined,
          )) ?? {};
        if (!response.ok) {
          throw new Error(
            apiErrorMessage(
              body,
              response.status === 404
                ? "Backend does not expose the safe code bundle ingestion endpoint"
                : `Code ingestion failed: ${response.status}`,
            ),
          );
        }
        return normalizeAdvancedIngestionResponse(
          body,
          "Code ingestion response did not include a job id",
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Code ingestion failed";
        setAdvancedError(message);
        return null;
      } finally {
        setAdvancedSubmitting(false);
      }
    },
    [tenantId],
  );

  const ingestFeed = useCallback(
    async (
      payload: FeedIngestionPayload,
    ): Promise<AdvancedIngestionResponse | null> => {
      const scope = currentScope();
      setAdvancedSubmitting(true);
      setAdvancedError(null);
      try {
        const headers = mergeHeaders(
          { "Content-Type": "application/json" },
          tenantRequestHeaders(scope.tenantId),
        );
        const response = await fetch(resolveApiUrl("/v1/ingestion/feeds"), {
          method: "POST",
          credentials: "include",
          headers,
          body: JSON.stringify(payload),
        });
        let body =
          (await readJsonResponse<Record<string, unknown>>(response).catch(
            () => undefined,
          )) ?? {};
        if (!isCurrentScope(scope)) return null;
        if (response.ok)
          return normalizeAdvancedIngestionResponse(
            body,
            "Feed ingestion response did not include a job id",
          );

        if (response.status === 404) {
          const legacyPayload = {
            ...(payload.config ?? {}),
            feed_urls: [payload.url],
            collection: payload.collection,
          };
          const legacyResponse = await fetch(
            resolveApiUrl("/v1/ingestion/feeds/poll"),
            {
              method: "POST",
              credentials: "include",
              headers,
              body: JSON.stringify(legacyPayload),
            },
          );
          body =
            (await readJsonResponse<Record<string, unknown>>(
              legacyResponse,
            ).catch(() => undefined)) ?? {};
          if (!isCurrentScope(scope)) return null;
          if (!legacyResponse.ok) {
            throw new Error(
              apiErrorMessage(
                body,
                `Feed ingestion failed: ${legacyResponse.status}`,
              ),
            );
          }
          return normalizeAdvancedIngestionResponse(
            body,
            "Feed ingestion response did not include a job id",
          );
        }

        throw new Error(
          apiErrorMessage(body, `Feed ingestion failed: ${response.status}`),
        );
      } catch (err) {
        if (!isCurrentScope(scope)) return null;
        const message =
          err instanceof Error ? err.message : "Feed ingestion failed";
        setAdvancedError(message);
        return null;
      } finally {
        if (isCurrentScope(scope)) setAdvancedSubmitting(false);
      }
    },
    [currentScope, isCurrentScope],
  );

  const getJobStatus = useCallback(
    async (jobId: string): Promise<IngestionJob | null> => {
      try {
        return await fetchApi<IngestionJob>(`/ingest/status/${jobId}`, {
          headers: tenantRequestHeaders(tenantId),
        });
      } catch {
        return null;
      }
    },
    [tenantId],
  );

  const listJobs = useCallback(async (): Promise<IngestionJob[]> => {
    try {
      const response = await fetchApi<{ jobs: IngestionJob[] }>(
        "/ingest/jobs",
        {
          headers: tenantRequestHeaders(tenantId),
        },
      );
      return response.jobs;
    } catch {
      return [];
    }
  }, [tenantId]);

  return {
    uploading,
    advancedSubmitting,
    error,
    advancedError,
    uploadFile,
    ingestCodeBundle,
    ingestFeed,
    getIngestionCapabilities,
    getJobStatus,
    listJobs,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// RETRIEVAL HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useRetrieval() {
  const { tenantId } = useTenant();
  const [state, setState] = useState<UseFetchState<RetrievalResponse>>({
    data: null,
    loading: false,
    error: null,
  });

  const query = useCallback(
    async (
      queryText: string,
      options?: { tenant_id?: string; collection?: string; top_k?: number },
    ) => {
      setState({ data: null, loading: true, error: null });

      try {
        const data = await fetchApi<RetrievalResponse>("/v1/query", {
          method: "POST",
          headers: tenantRequestHeaders(options?.tenant_id ?? tenantId),
          body: JSON.stringify({
            query: queryText,
            tenant_id: options?.tenant_id || tenantId,
            collection: options?.collection || null,
            top_k: options?.top_k || null,
          }),
        });
        const normalized = normalizeRetrievalResponse(data);
        setState({ data: normalized, loading: false, error: null });
        return normalized;
      } catch (err) {
        const message = err instanceof Error ? err.message : "Query failed";
        setState({ data: null, loading: false, error: message });
        return null;
      }
    },
    [tenantId],
  );

  return {
    ...state,
    query,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// FEEDBACK HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useFeedback() {
  const { tenantId } = useTenant();

  const submitFeedback = useCallback(
    async (payload: FeedbackRequest): Promise<FeedbackResponse> => {
      return await fetchApi<FeedbackResponse>("/v1/feedback", {
        method: "POST",
        headers: tenantRequestHeaders(tenantId),
        body: JSON.stringify(payload),
      });
    },
    [tenantId],
  );

  return { submitFeedback };
}

// ═══════════════════════════════════════════════════════════════════════════════
// DATABASE HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export interface DocumentEntityExtractionResponse {
  job_id: string;
  status: string;
  job?: IngestionJob;
}

export function useDatabase() {
  const [loading, setLoading] = useState(false);
  const { tenantId, subjectId } = useTenant();

  const getStats = useCallback(async (): Promise<DatabaseStats | null> => {
    setLoading(true);
    try {
      return await fetchApi<DatabaseStats>("/database/stats", {
        headers: { "X-Tenant-ID": tenantId },
      });
    } catch {
      return null;
    } finally {
      setLoading(false);
    }
  }, [tenantId]);

  const listDocuments = useCallback(
    async (
      limit = 50,
      offset = 0,
    ): Promise<{ documents: Document[] } | null> => {
      setLoading(true);
      try {
        return await fetchApi<{ documents: Document[] }>(
          `/database/documents?limit=${limit}&offset=${offset}`,
          { headers: { "X-Tenant-ID": tenantId } },
        );
      } catch {
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const listEntities = useCallback(
    async (
      limit = 50,
      offset = 0,
      entityType?: string,
    ): Promise<{ entities: Entity[] } | null> => {
      setLoading(true);
      try {
        const typeParam = entityType ? `&entity_type=${entityType}` : "";
        return await fetchApi<{ entities: Entity[] }>(
          `/database/entities?limit=${limit}&offset=${offset}${typeParam}`,
          { headers: { "X-Tenant-ID": tenantId } },
        );
      } catch {
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const deleteDocument = useCallback(
    async (
      documentId: string,
    ): Promise<{ status: string; error?: string } | null> => {
      try {
        return await fetchApi<{ status: string; error?: string }>(
          `/database/documents/${documentId}`,
          {
            method: "DELETE",
            headers: { "X-Tenant-ID": tenantId },
          },
        );
      } catch (err) {
        const message = err instanceof Error ? err.message : "Delete failed";
        return { status: "error", error: message };
      }
    },
    [tenantId],
  );

  const getDocumentDetails = useCallback(
    async (documentId: string): Promise<DocumentDetails | null> => {
      setLoading(true);
      try {
        return await fetchApi<DocumentDetails>(
          `/database/documents/${documentId}/details`,
          { headers: { "X-Tenant-ID": tenantId } },
        );
      } catch {
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const extractDocumentEntities = useCallback(
    async (
      documentId: string,
      chunkIds: string[] = [],
      signal?: AbortSignal,
    ): Promise<DocumentEntityExtractionResponse> => {
      return await fetchApi<DocumentEntityExtractionResponse>(
        `/v1/ingestion/documents/${encodeURIComponent(documentId)}/extract`,
        {
          method: "POST",
          headers: tenantRequestHeaders(tenantId, subjectId),
          signal,
          body: JSON.stringify({ chunk_ids: chunkIds }),
        },
      );
    },
    [subjectId, tenantId],
  );
  const downloadDocument = useCallback(
    async (
      documentId: string,
      fileName?: string,
      signal?: AbortSignal,
    ): Promise<boolean> => {
      try {
        const response = await fetch(
          resolveApiUrl(`/documents/${documentId}/download`),
          {
            credentials: "include",
            headers: tenantRequestHeaders(tenantId),
            signal,
          },
        );
        if (!response.ok || signal?.aborted) {
          return false;
        }
        const blob = await response.blob();
        if (signal?.aborted) {
          return false;
        }
        const url = window.URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = fileName || documentId;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.URL.revokeObjectURL(url);
        return true;
      } catch {
        return false;
      }
    },
    [tenantId],
  );

  return {
    loading,
    getStats,
    listDocuments,
    listEntities,
    deleteDocument,
    getDocumentDetails,
    extractDocumentEntities,
    downloadDocument,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// CONFIG HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export interface ConfigResponse {
  config: Record<string, ConfigItem>;
  categories: string[];
  audit_history?: ConfigAuditRecord[];
}

interface ConfigRequestOptions {
  signal?: AbortSignal;
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

export function useConfig() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { tenantId } = useTenant();
  const tenantRef = useRef(tenantId);
  const tenantGenerationRef = useRef(0);
  const activeRequestRef = useRef(0);

  if (tenantRef.current !== tenantId) {
    tenantRef.current = tenantId;
    tenantGenerationRef.current += 1;
  }

  const beginRequest = useCallback(() => {
    const request = {
      id: activeRequestRef.current + 1,
      tenantId,
      generation: tenantGenerationRef.current,
    };
    activeRequestRef.current = request.id;
    setLoading(true);
    setError(null);
    return request;
  }, [tenantId]);

  const requestIsCurrent = useCallback(
    (request: { id: number; tenantId: string; generation: number }) =>
      activeRequestRef.current === request.id &&
      tenantRef.current === request.tenantId &&
      tenantGenerationRef.current === request.generation,
    [],
  );

  const finishRequest = useCallback(
    (request: { id: number; tenantId: string; generation: number }) => {
      if (requestIsCurrent(request)) setLoading(false);
    },
    [requestIsCurrent],
  );

  const setRequestError = useCallback(
    (
      request: { id: number; tenantId: string; generation: number },
      err: unknown,
      fallback: string,
    ) => {
      if (!requestIsCurrent(request)) return;
      const message = err instanceof Error ? err.message : fallback;
      setError(message);
    },
    [requestIsCurrent],
  );

  const getConfig = useCallback(
    async (
      options: ConfigRequestOptions = {},
    ): Promise<ConfigResponse | null> => {
      const request = beginRequest();
      try {
        const data = await fetchApi<ConfigResponse>("/config", {
          headers: tenantRequestHeaders(request.tenantId),
          signal: options.signal,
        });
        return requestIsCurrent(request) ? data : null;
      } catch (err) {
        if (isAbortError(err)) return null;
        setRequestError(request, err, "Failed to load config");
        return null;
      } finally {
        finishRequest(request);
      }
    },
    [beginRequest, finishRequest, requestIsCurrent, setRequestError],
  );

  const updateConfig = useCallback(
    async (updates: Record<string, unknown>): Promise<boolean> => {
      const request = beginRequest();
      try {
        await fetchApi("/config", {
          method: "POST",
          headers: tenantRequestHeaders(request.tenantId),
          body: JSON.stringify({ updates }),
        });
        return requestIsCurrent(request);
      } catch (err) {
        setRequestError(request, err, "Failed to update config");
        return false;
      } finally {
        finishRequest(request);
      }
    },
    [beginRequest, finishRequest, requestIsCurrent, setRequestError],
  );

  const resetConfig = useCallback(
    async (configKeys: string[]): Promise<boolean> => {
      const request = beginRequest();
      try {
        await fetchApi("/config/reset", {
          method: "POST",
          headers: tenantRequestHeaders(request.tenantId),
          body: JSON.stringify({ keys: configKeys }),
        });
        return requestIsCurrent(request);
      } catch (err) {
        setRequestError(request, err, "Failed to reset config");
        return false;
      } finally {
        finishRequest(request);
      }
    },
    [beginRequest, finishRequest, requestIsCurrent, setRequestError],
  );

  const reloadConfig = useCallback(async (): Promise<boolean> => {
    const request = beginRequest();
    try {
      await fetchApi("/config/reload", {
        method: "POST",
        headers: tenantRequestHeaders(request.tenantId),
      });
      return requestIsCurrent(request);
    } catch (err) {
      setRequestError(request, err, "Failed to reload config");
      return false;
    } finally {
      finishRequest(request);
    }
  }, [beginRequest, finishRequest, requestIsCurrent, setRequestError]);

  return {
    loading,
    error,
    getConfig,
    updateConfig,
    resetConfig,
    reloadConfig,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// METRICS HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useMetrics(tenantId?: string | null) {
  const cleanTenantId = tenantId?.trim() || null;
  const tenantGenerationRef = useRef(0);
  const currentTenantRef = useRef(cleanTenantId);
  const [state, setState] = useState<
    UseFetchState<MetricsResponse> & { tenantId: string | null }
  >({
    tenantId: cleanTenantId,
    data: null,
    loading: false,
    error: null,
  });

  useEffect(() => {
    currentTenantRef.current = cleanTenantId;
    tenantGenerationRef.current += 1;
  }, [cleanTenantId]);

  const isCurrentMetricsRequest = useCallback(
    (generation: number, requestTenantId: string) =>
      generation === tenantGenerationRef.current &&
      requestTenantId === currentTenantRef.current,
    [],
  );

  const fetchMetrics = useCallback(async () => {
    if (!cleanTenantId) {
      setState({ tenantId: null, data: null, loading: false, error: null });
      return null;
    }
    const requestGeneration = tenantGenerationRef.current;
    setState((s) => ({
      tenantId: cleanTenantId,
      data: s.tenantId === cleanTenantId ? s.data : null,
      loading: true,
      error: null,
    }));
    try {
      const data = await fetchApi<MetricsResponse>("/metrics", {
        headers: { "X-Tenant-ID": cleanTenantId },
      });
      if (!isCurrentMetricsRequest(requestGeneration, cleanTenantId)) {
        return null;
      }
      setState({ tenantId: cleanTenantId, data, loading: false, error: null });
      return data;
    } catch (err) {
      if (!isCurrentMetricsRequest(requestGeneration, cleanTenantId)) {
        return null;
      }
      const message =
        err instanceof Error ? err.message : "Failed to load metrics";
      setState({
        tenantId: cleanTenantId,
        data: null,
        loading: false,
        error: message,
      });
      return null;
    }
  }, [cleanTenantId, isCurrentMetricsRequest]);

  const visibleState =
    state.tenantId === cleanTenantId
      ? state
      : { data: null, loading: false, error: null };

  return {
    ...visibleState,
    fetchMetrics,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// GRAPH VISUALIZATION
// ═══════════════════════════════════════════════════════════════════════════════

export interface GraphNode {
  id: string;
  name: string;
  type: string;
  mentions: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  type: string;
  confidence: number | null;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats: {
    total_nodes: number;
    total_edges: number;
    entity_types: string[];
  };
  error?: string;
  metadata?: Record<string, unknown>;
}

export interface GraphEntityMention {
  chunk_id: string;
  char_start: number | null;
  char_end: number | null;
  confidence: number | null;
  text_snippet: string;
  document: string;
}

export interface GraphEntityRelation {
  id: string;
  type: string;
  confidence: number | null;
  target?: { id: string; name: string; type: string };
  source?: { id: string; name: string; type: string };
}

export interface EntityDetails {
  entity: {
    id: string;
    name: string;
    type: string;
    tenant_id: string;
  };
  mentions: GraphEntityMention[];
  relations: {
    outgoing: GraphEntityRelation[];
    incoming: GraphEntityRelation[];
  };
  stats: {
    mention_count: number;
    outgoing_relations: number;
    incoming_relations: number;
  };
}

export interface GraphOperationResponse {
  api_version: string;
  tenant_id: string;
  subject_id?: string;
  operation: string;
  status: string;
  provider?: string;
  health?: Record<string, unknown>;
  results?: Array<Record<string, unknown>>;
  records?: Array<Record<string, unknown>>;
  event?: Record<string, unknown>;
  projection?: Record<string, unknown>;
  projections?: Array<Record<string, unknown>>;
  checked_count?: number;
  invalid_count?: number;
  reachable?: boolean | null;
  reachability_status?: "checked" | "not_checked";
  record_count?: number;
  projection_count?: number;
  decayed_confidence?: number;
  decay_factor?: number;
  external_services_used?: boolean;
  [key: string]: unknown;
}

export interface UrlHealthPayload {
  urls: string[];
  allow_hosts?: string[];
  fetch_http?: boolean;
}

export interface CascadeDependencyPayload {
  upstream_fact_id: string;
  downstream_fact_id: string;
  dependency_type?: string;
  confidence?: number;
}

export interface CascadeReevaluatePayload {
  fact_id: string;
  event_id: string;
  trigger?: string;
  confidence?: number;
  dependencies?: CascadeDependencyPayload[];
  max_depth?: number;
  min_dependency_confidence?: number;
  occurred_at?: string;
}

export interface TemporalDecayPayload {
  confidence: number;
  information_type: string;
  fact_timestamp: string;
  reference_timestamp: string;
  enabled?: boolean;
}

export interface GraphEventPayload {
  topic_id: string;
  fact_id: string;
  event_type: string;
  occurred_at: string;
  /** Legacy client claim retained as metadata.claimed_actor; server subject is authoritative. */
  actor?: string;
  source_id: string;
  confidence: number;
  payload?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  sequence?: number;
}

export function useGraph() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { tenantId } = useTenant();

  const getGraphData = useCallback(
    async (limit?: number): Promise<GraphData | null> => {
      setLoading(true);
      setError(null);
      try {
        const queryParam = limit !== undefined ? `?limit=${limit}` : "";
        const data = await fetchApi<GraphData>(`/graph/data${queryParam}`, {
          headers: { "X-Tenant-ID": tenantId },
        });
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load graph data";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getEntityDetails = useCallback(
    async (entityId: string): Promise<EntityDetails | null> => {
      try {
        return await fetchApi<EntityDetails>(`/graph/entity/${entityId}`, {
          headers: { "X-Tenant-ID": tenantId },
        });
      } catch (err) {
        console.error("Failed to load entity details:", err);
        return null;
      }
    },
    [tenantId],
  );

  return {
    loading,
    error,
    getGraphData,
    getEntityDetails,
  };
}

export function useGraphOperations() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runOperation = useCallback(
    async <T extends GraphOperationResponse>(
      endpoint: string,
      options: RequestInit = {},
    ): Promise<T | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<T>(endpoint, {
          ...options,
          headers: mergeHeaders(
            tenantRequestHeaders(tenantId),
            options.headers,
          ),
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Graph operation failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getProviderStatus = useCallback(
    (limit = 1) =>
      runOperation(
        `/v1/graphs/provider-status?limit=${encodeURIComponent(String(limit))}`,
      ),
    [runOperation],
  );

  const checkProvenanceUrls = useCallback(
    (payload: UrlHealthPayload) =>
      runOperation("/v1/graphs/provenance-url-health", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    [runOperation],
  );

  const cascadeReevaluate = useCallback(
    (payload: CascadeReevaluatePayload) =>
      runOperation("/v1/graphs/cascade-reevaluate", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    [runOperation],
  );

  const applyTemporalDecay = useCallback(
    (payload: TemporalDecayPayload) =>
      runOperation("/v1/graphs/temporal-decay", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    [runOperation],
  );

  const appendGraphEvent = useCallback(
    (payload: GraphEventPayload) =>
      runOperation("/v1/graphs/events", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    [runOperation],
  );

  const replayGraphEvents = useCallback(
    (topicId: string, visibleOnly = false) => {
      const query = new URLSearchParams({
        topic_id: topicId,
        visible_only: String(visibleOnly),
      });
      return runOperation(`/v1/graphs/events/replay?${query.toString()}`);
    },
    [runOperation],
  );

  return {
    loading,
    error,
    getProviderStatus,
    checkProvenanceUrls,
    cascadeReevaluate,
    applyTemporalDecay,
    appendGraphEvent,
    replayGraphEvents,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// MEMORY
// ═══════════════════════════════════════════════════════════════════════════════

export interface MemoryRecord {
  memory_id: string;
  tenant_id: string;
  subject_id: string;
  text: string;
  evidence_links: Array<Record<string, unknown>>;
  metadata: Record<string, unknown>;
  scope: string;
  status: string;
  fact_key?: string | null;
  fact_value?: string | null;
  session_id?: string | null;
  agent_id?: string | null;
  source_trace_id?: string | null;
  confidence: number;
  created_at: string;
  updated_at: string;
  expires_at?: string | null;
  deleted_at?: string | null;
  compression: Record<string, unknown>;
  contradiction: Record<string, unknown>;
  retention: Record<string, unknown>;
}

export interface MemoryApiResponse {
  provider: string;
  tenant_id: string;
  subject_id: string;
  compression_enabled: boolean;
  memory?: MemoryRecord;
  memories?: MemoryRecord[];
  deleted?: number;
  expired?: number;
}

export interface MemoryCreatePayload {
  memory_id?: string;
  text: string;
  metadata?: Record<string, unknown>;
  scope?: string;
  status?: string;
  session_id?: string;
  agent_id?: string;
  source_trace_id?: string;
  confidence?: number;
  compression?: Record<string, unknown>;
}

export interface MemorySearchPayload {
  query: string;
  top_k?: number;
  scopes?: string[];
  include_pending?: boolean;
  include_expired?: boolean;
  filters?: Record<string, unknown>;
}

export function useMemory() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const request = useCallback(
    async <T>(
      endpoint: string,
      options: RequestInit = {},
    ): Promise<T | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<T>(endpoint, {
          ...options,
          headers: mergeHeaders(
            tenantRequestHeaders(tenantId),
            options.headers,
          ),
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Memory request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const exportMemories = useCallback(
    (includeDeleted = false) =>
      request<MemoryApiResponse>(
        `/v1/memory/export?include_deleted=${includeDeleted ? "true" : "false"}`,
      ),
    [request],
  );

  const searchMemories = useCallback(
    (payload: MemorySearchPayload) =>
      request<MemoryApiResponse>("/v1/memory/search", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    [request],
  );

  const createMemory = useCallback(
    (payload: MemoryCreatePayload) =>
      request<MemoryApiResponse>("/v1/memory", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    [request],
  );

  const deleteMemory = useCallback(
    (memoryId: string) =>
      request<MemoryApiResponse>(`/v1/memory/${encodeURIComponent(memoryId)}`, {
        method: "DELETE",
      }),
    [request],
  );

  return {
    loading,
    error,
    exportMemories,
    searchMemories,
    createMemory,
    deleteMemory,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// AUTONOMOUS ORCHESTRATION LOOP
// ═══════════════════════════════════════════════════════════════════════════════

export interface OrchestrationLoopPayload {
  objectives: string[];
  collection?: string;
  job_id?: string;
  idempotency_key?: string;
  max_iterations?: number;
  metadata?: Record<string, unknown>;
}

export interface OrchestrationJobSummary {
  job_id: string;
  tenant_id: string;
  workflow_name: string;
  status: string;
  active_step?: string | null;
  completed_steps: string[];
}

export interface OrchestrationLoopResponse {
  api_version: string;
  tenant_id: string;
  job: OrchestrationJobSummary;
  result: {
    success?: boolean;
    results?: Record<string, unknown>[];
    queue?: Record<string, unknown>[];
    status?: Record<string, unknown>;
  };
  metadata: {
    subject_id?: string | null;
    collection?: string | null;
    idempotency_key?: string | null;
    checkpoint_count?: number;
    max_iterations?: number;
  };
  error?: string | null;
  reason?: string;
}

function canRecoverLoopSubmission(error: unknown, tenantId: string, jobId?: string): boolean {
  if (!jobId) return false;
  if (!(error instanceof ApiHttpError)) return true;
  if (error.status < 500 && error.status !== 408) return false;
  const detail = error.body.detail;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const body = detail as Record<string, unknown>;
    if (body.job && typeof body.job === "object") {
      const job = body.job as Record<string, unknown>;
      return body.tenant_id === tenantId && job.tenant_id === tenantId && job.job_id === jobId;
    }
    // A structured rejection without a persisted job is a failed prerequisite.
    if (typeof body.reason === "string") return false;
  }
  return true;
}

export function useOrchestrationLoop() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const failedSubmission = useRef<{
    tenantId: string;
    jobId?: string;
    message: string;
    recoverable: boolean;
  } | null>(null);

  const submitLoop = useCallback(
    async (
      payload: OrchestrationLoopPayload,
    ): Promise<OrchestrationLoopResponse | null> => {
      setLoading(true);
      setError(null);
      failedSubmission.current = null;
      try {
        return await fetchApi<OrchestrationLoopResponse>("/v1/agents/loop", {
          method: "POST",
          headers: tenantRequestHeaders(tenantId),
          body: JSON.stringify(payload),
        });
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Orchestration loop request failed";
        failedSubmission.current = {
          tenantId,
          jobId: payload.job_id,
          message,
          recoverable: canRecoverLoopSubmission(err, tenantId, payload.job_id),
        };
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getLoopJob = useCallback(
    async (
      jobId: string,
      options: { recoverSubmission?: boolean } = {},
    ): Promise<OrchestrationLoopResponse | null> => {
      const submission = options.recoverSubmission ? failedSubmission.current : null;
      if (options.recoverSubmission && (
        !submission?.recoverable || submission.tenantId !== tenantId || submission.jobId !== jobId
      )) return null;
      setLoading(true);
      if (!submission) setError(null);
      try {
        const result = await fetchApi<OrchestrationLoopResponse>(
          `/v1/agents/loop/${encodeURIComponent(jobId)}`,
          { headers: tenantRequestHeaders(tenantId) },
        );
        setError(null);
        if (failedSubmission.current === submission) failedSubmission.current = null;
        return result;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Orchestration loop status request failed";
        setError(submission?.message ?? message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const resumeLoopJob = useCallback(
    async (jobId: string): Promise<OrchestrationLoopResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<OrchestrationLoopResponse>(
          `/v1/agents/loop/${encodeURIComponent(jobId)}/resume`,
          { method: "POST", headers: tenantRequestHeaders(tenantId) },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Orchestration loop resume failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const stopLoopJob = useCallback(
    async (jobId: string): Promise<OrchestrationLoopResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<OrchestrationLoopResponse>(
          `/v1/agents/loop/${encodeURIComponent(jobId)}/stop`,
          { method: "POST", headers: tenantRequestHeaders(tenantId) },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Orchestration loop stop failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return { loading, error, submitLoop, getLoopJob, resumeLoopJob, stopLoopJob };
}

// ═══════════════════════════════════════════════════════════════════════════════
// HUMAN REVIEW AND AGENT BUDGETS
// ═══════════════════════════════════════════════════════════════════════════════

export interface HumanReviewProposal {
  review_id: string;
  tenant_id?: string;
  subject_id?: string;
  job_id?: string;
  workflow_name?: string;
  step?: string;
  action?: Record<string, unknown>;
  evidence?: Record<string, unknown>;
  config?: Record<string, unknown>;
  action_hash?: string;
  evidence_hash?: string;
  config_hash?: string;
  proposal_hash?: string;
  status: string;
  created_at?: string;
  updated_at?: string;
  idempotency_key?: string | null;
  reviewer_subject_id?: string | null;
  decision?: string | null;
  reason?: string | null;
  decision_idempotency_key?: string | null;
  applied_at?: string | null;
  metadata?: Record<string, unknown>;
}

export interface HumanReviewListResponse {
  reviews: HumanReviewProposal[];
}

export interface HumanReviewDecisionPayload {
  decision: "approved" | "rejected";
  reason: string;
  expected_status?: string;
  idempotency_key?: string;
}

export function useHumanReviews() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const listHumanReviews = useCallback(
    async (params?: {
      status_filter?: string;
      job_id?: string;
    }): Promise<HumanReviewProposal[] | null> => {
      setLoading(true);
      setError(null);
      const search = new URLSearchParams();
      if (params?.status_filter)
        search.set("status_filter", params.status_filter);
      if (params?.job_id) search.set("job_id", params.job_id);
      try {
        const suffix = search.toString() ? `?${search.toString()}` : "";
        const response = await fetchApi<HumanReviewListResponse>(
          `/v1/agents/human-reviews${suffix}`,
          { headers: tenantRequestHeaders(tenantId) },
        );
        return response.reviews;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Human review list request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getHumanReview = useCallback(
    async (reviewId: string): Promise<HumanReviewProposal | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<HumanReviewProposal>(
          `/v1/agents/human-reviews/${encodeURIComponent(reviewId)}`,
          { headers: tenantRequestHeaders(tenantId) },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Human review detail request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const decideHumanReview = useCallback(
    async (
      reviewId: string,
      payload: HumanReviewDecisionPayload,
    ): Promise<HumanReviewProposal | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<HumanReviewProposal>(
          `/v1/agents/human-reviews/${encodeURIComponent(reviewId)}/decision`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify(payload),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Human review decision request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return {
    loading,
    error,
    listHumanReviews,
    getHumanReview,
    decideHumanReview,
  };
}

export interface AgentBudgetResponse {
  session_id: string;
  tenant_id: string;
  subject_id?: string;
  enabled: boolean;
  max_tokens_per_session?: number | null;
  max_cost_per_session?: number | null;
  used_tokens: number;
  reserved_tokens: number;
  used_cost: number;
  reserved_cost: number;
  remaining_tokens?: number | null;
  remaining_cost?: number | null;
  reservations: Record<string, unknown>[];
}

export function useAgentBudget() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const getCurrentBudgetSession =
    useCallback(async (): Promise<AgentBudgetResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AgentBudgetResponse>(
          "/v1/agents/budget/current",
          { headers: tenantRequestHeaders(tenantId) },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Current budget request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const getBudgetSession = useCallback(
    async (sessionId: string): Promise<AgentBudgetResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AgentBudgetResponse>(
          `/v1/agents/budget/sessions/${encodeURIComponent(sessionId)}`,
          { headers: tenantRequestHeaders(tenantId) },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Budget status request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const resetBudgetSession = useCallback(
    async (
      sessionId: string,
      reason?: string,
    ): Promise<AgentBudgetResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AgentBudgetResponse>(
          `/v1/agents/budget/sessions/${encodeURIComponent(sessionId)}/reset`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify(
              reason?.trim() ? { reason: reason.trim() } : {},
            ),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Budget reset request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return {
    loading,
    error,
    getCurrentBudgetSession,
    getBudgetSession,
    resetBudgetSession,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// AGENT WORKFORCE
// ═══════════════════════════════════════════════════════════════════════════════

export type WorkforceTaskType = "code" | "search" | "document" | "multimodal";

export interface WorkforceTaskPayload {
  task_id: string;
  task_type: WorkforceTaskType;
  objective: string;
  content?: string;
  metadata?: Record<string, unknown>;
}

export interface WorkforceRunPayload {
  tasks: WorkforceTaskPayload[];
  collection?: string;
  job_id?: string;
  idempotency_key?: string;
  metadata?: Record<string, unknown>;
}

export interface WorkforceJobSummary {
  job_id: string;
  tenant_id: string;
  workflow_name: string;
  status: string;
  active_step?: string | null;
  completed_steps: string[];
}

export interface WorkforceAgentResult {
  task_id: string;
  task_type: string;
  agent_id: string;
  output: string;
  tool_names: string[];
  metadata: Record<string, unknown>;
  success: boolean;
  error?: string | null;
}

export interface WorkforceResponse {
  api_version: string;
  tenant_id: string;
  job: WorkforceJobSummary;
  result: {
    run_id?: string;
    status?: string;
    success?: boolean;
    results?: WorkforceAgentResult[];
    metadata?: Record<string, unknown>;
  };
  metadata: {
    subject_id?: string | null;
    collection?: string | null;
    idempotency_key?: string | null;
  };
  error?: string | null;
  reason?: string;
}

export interface AgentToolPolicy {
  enabled: boolean;
  requires_confirmation: boolean;
}

export interface AgentToolDescriptor {
  name: string;
  description: string;
  schema: Record<string, unknown>;
  policy: AgentToolPolicy;
  available: boolean;
  unavailable_reason?: string | null;
}

export interface AgentToolsResponse {
  tenant_id: string;
  tools: AgentToolDescriptor[];
}

export function useWorkforce() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const lastSubmitRecoverableRef = useRef(false);

  const submitWorkforce = useCallback(
    async (payload: WorkforceRunPayload): Promise<WorkforceResponse | null> => {
      setLoading(true);
      setError(null);
      lastSubmitRecoverableRef.current = false;
      try {
        return await fetchApi<WorkforceResponse>("/v1/agents/workforce", {
          method: "POST",
          headers: tenantRequestHeaders(tenantId),
          body: JSON.stringify(payload),
        });
      } catch (err) {
        lastSubmitRecoverableRef.current = !(err instanceof ApiHttpError);
        const message =
          err instanceof Error ? err.message : "Workforce request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getWorkforceJob = useCallback(
    async (jobId: string): Promise<WorkforceResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<WorkforceResponse>(
          `/v1/agents/workforce/${encodeURIComponent(jobId)}`,
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Workforce status request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const resumeWorkforce = useCallback(
    async (jobId: string): Promise<WorkforceResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<WorkforceResponse>(
          `/v1/agents/workforce/${encodeURIComponent(jobId)}/resume`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Workforce resume failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const wasLastSubmitRecoverable = useCallback(
    () => lastSubmitRecoverableRef.current,
    [],
  );

  return {
    loading,
    error,
    submitWorkforce,
    getWorkforceJob,
    resumeWorkforce,
    wasLastSubmitRecoverable,
  };
}

export interface AdversarialRunPayload {
  query: string;
  collection?: string;
  job_id?: string;
  idempotency_key?: string;
  metadata?: Record<string, unknown>;
}

export interface AdversarialJobSummary {
  job_id: string;
  tenant_id: string;
  workflow_name: string;
  status: string;
  active_step?: string | null;
  completed_steps: string[];
}

export interface AdversarialPhaseResult {
  phase?: string;
  content?: string;
  success?: boolean;
  metadata?: Record<string, unknown>;
}

export interface AdversarialResponse {
  api_version: string;
  tenant_id: string;
  job: AdversarialJobSummary;
  result: {
    query?: string;
    answer?: string;
    steps?: AdversarialPhaseResult[];
    claims?: Record<string, unknown>[];
    evidence?: Record<string, unknown>[];
    counterarguments?: Record<string, unknown>[];
    uncertainty?: Record<string, unknown>[];
    metadata?: Record<string, unknown>;
  };
  metadata: {
    subject_id?: string | null;
    collection?: string | null;
    idempotency_key?: string | null;
    checkpoint_count?: number;
  };
  error?: string | null;
  reason?: string;
}

export function useAdversarialAgent() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submitAdversarial = useCallback(
    async (
      payload: AdversarialRunPayload,
    ): Promise<AdversarialResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AdversarialResponse>("/v1/agents/adversarial", {
          method: "POST",
          headers: tenantRequestHeaders(tenantId),
          body: JSON.stringify(payload),
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Adversarial request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getAdversarialJob = useCallback(
    async (jobId: string): Promise<AdversarialResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AdversarialResponse>(
          `/v1/agents/adversarial/${encodeURIComponent(jobId)}`,
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Adversarial status request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const resumeAdversarial = useCallback(
    async (jobId: string): Promise<AdversarialResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AdversarialResponse>(
          `/v1/agents/adversarial/${encodeURIComponent(jobId)}/resume`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Adversarial resume failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return {
    loading,
    error,
    submitAdversarial,
    getAdversarialJob,
    resumeAdversarial,
  };
}

export function useAgentTools() {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadTools = useCallback(
    async (
      params: { collection?: string; agent_id?: string } = {},
    ): Promise<AgentToolsResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        const query = new URLSearchParams();
        if (params.collection?.trim())
          query.set("collection", params.collection.trim());
        if (params.agent_id?.trim())
          query.set("agent_id", params.agent_id.trim());
        const suffix = query.size ? `?${query.toString()}` : "";
        return await fetchApi<AgentToolsResponse>(`/v1/agents/tools${suffix}`, {
          headers: tenantRequestHeaders(tenantId),
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Agent tools request failed";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return { loading, error, loadTools };
}

// ═══════════════════════════════════════════════════════════════════════════════
// HEALTH CHECK
// ═══════════════════════════════════════════════════════════════════════════════

export async function checkHealth(): Promise<boolean> {
  try {
    await fetchApi<{ status: string }>("/health");
    return true;
  } catch {
    return false;
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// REVIEW QUEUE
// ═══════════════════════════════════════════════════════════════════════════════

export type ReviewQueueResponse = {
  candidate_facts: ReviewQueueItem[];
};

export type ReviewDecisionResponse = {
  candidate_fact: ReviewQueueItem;
};

export type ReviewDecisionFailure = {
  status: number;
  reason?: string;
  failed_gates: string[];
  message: string;
};

export type ReviewDecisionOutcome =
  | { ok: true; response: ReviewDecisionResponse }
  | { ok: false; error: ReviewDecisionFailure };

function reviewDecisionFailure(error: unknown): ReviewDecisionFailure {
  if (error instanceof ApiHttpError) {
    const rawDetail = error.body.detail;
    const detail =
      rawDetail && typeof rawDetail === "object"
        ? (rawDetail as Record<string, unknown>)
        : {};
    const failedGates = Array.isArray(detail.failed_gates)
      ? detail.failed_gates.filter(
          (gate): gate is string => typeof gate === "string" && gate.length > 0,
        )
      : [];
    return {
      status: error.status,
      reason: typeof detail.reason === "string" ? detail.reason : undefined,
      failed_gates: failedGates,
      message: error.message,
    };
  }
  return {
    status: 0,
    failed_gates: [],
    message: error instanceof Error ? error.message : "Failed to submit decision",
  };
}

export function useReviewQueue() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [items, setItems] = useState<ReviewQueueItem[]>([]);

  const getQueue = useCallback(
    async (tenantId?: string, subjectId?: string, signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<ReviewQueueResponse>("/v1/review/queue", {
          signal,
          headers: {
            ...(tenantId ? { "X-Tenant-ID": tenantId } : {}),
            ...(subjectId ? { "X-Subject-ID": subjectId } : {}),
          },
        });
        if (signal?.aborted) return;
        setItems(data.candidate_facts || []);
        return data;
      } catch (err: unknown) {
        if (signal?.aborted || isAbortError(err)) return;
        setError(
          err instanceof Error ? err.message : "Failed to load review queue",
        );
        setItems([]);
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [],
  );

  const decide = useCallback(
    async (
      tenantId: string | undefined,
      subjectId: string | undefined,
      factId: string,
      decision: "approve" | "reject",
      reason?: string,
      signal?: AbortSignal,
      expectedFingerprint?: string | null,
      overrideReason?: string,
    ): Promise<ReviewDecisionOutcome | undefined> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<ReviewDecisionResponse>(
          "/v1/review/decide",
          {
            method: "POST",
            signal,
            headers: {
              ...(tenantId ? { "X-Tenant-ID": tenantId } : {}),
              ...(subjectId ? { "X-Subject-ID": subjectId } : {}),
            },
            body: JSON.stringify({
              fact_id: factId,
              decision,
              reason,
              ...(expectedFingerprint
                ? { expected_fingerprint: expectedFingerprint }
                : {}),
              ...(overrideReason ? { override_reason: overrideReason } : {}),
            }),
          },
        );
        if (signal?.aborted) return;
        setItems((prev) => prev.filter((item) => item.fact_id !== factId));
        return { ok: true, response: data };
      } catch (err: unknown) {
        if (signal?.aborted || isAbortError(err)) return;
        const failure = reviewDecisionFailure(err);
        setError(failure.reason === "override_required" ? null : failure.message);
        return { ok: false, error: failure };
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [],
  );

  return { loading, error, items, getQueue, decide };
}

// ═══════════════════════════════════════════════════════════════════════════════
// ADMIN MODELS
// ═══════════════════════════════════════════════════════════════════════════════

export type AdminModelsResponse = {
  tenant_id: string;
  models: AdminModelConfig[];
  audit_history: ConfigAuditRecord[];
  connection_attempted: boolean;
};

export type AdminModelSaveResponse = AdminModelsResponse & {
  model_id: string;
  status: string;
};

export type AdminModelResetResponse = AdminModelsResponse & {
  reset_keys: string[];
  status: string;
};

export function useAdminModels() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [models, setModels] = useState<AdminModelConfig[]>([]);
  const [validations, setValidations] = useState<AdminModelValidation[]>([]);

  const requestHeaders = useCallback(
    (tenantId?: string, subjectId?: string) => ({
      ...(tenantId ? { "X-Tenant-ID": tenantId } : {}),
      ...(subjectId ? { "X-Subject-ID": subjectId } : {}),
    }),
    [],
  );

  const getModels = useCallback(
    async (tenantId?: string, subjectId?: string) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<AdminModelsResponse>("/v1/admin/models", {
          headers: requestHeaders(tenantId, subjectId),
        });
        setModels(data.models || []);
        return data;
      } catch (err: unknown) {
        setError(
          err instanceof Error ? err.message : "Failed to load admin models",
        );
        setModels([]);
      } finally {
        setLoading(false);
      }
    },
    [requestHeaders],
  );

  const validateModels = useCallback(
    async (
      tenantId?: string,
      subjectId?: string,
      updates: Record<string, unknown> = {},
    ) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<{ validation: AdminModelValidation }>(
          "/v1/admin/models/validate",
          {
            method: "POST",
            headers: requestHeaders(tenantId, subjectId),
            body: JSON.stringify({ updates }),
          },
        );
        setValidations([data.validation]);
        return data.validation;
      } catch (err: unknown) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to validate admin models",
        );
        setValidations([]);
      } finally {
        setLoading(false);
      }
    },
    [requestHeaders],
  );

  const saveModel = useCallback(
    async (
      tenantId: string | undefined,
      subjectId: string | undefined,
      modelId: string,
      updates: Record<string, unknown>,
    ) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<AdminModelSaveResponse>(
          `/v1/admin/models/${modelId}`,
          {
            method: "PUT",
            headers: requestHeaders(tenantId, subjectId),
            body: JSON.stringify({ updates }),
          },
        );
        setModels(data.models || []);
        return data;
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Failed to save model");
      } finally {
        setLoading(false);
      }
    },
    [requestHeaders],
  );

  const resetModels = useCallback(
    async (tenantId?: string, subjectId?: string, modelIds: string[] = []) => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<AdminModelResetResponse>(
          "/v1/admin/models/reset",
          {
            method: "POST",
            headers: requestHeaders(tenantId, subjectId),
            body: JSON.stringify({ model_ids: modelIds }),
          },
        );
        setModels(data.models || []);
        setValidations([]);
        return data;
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Failed to reset models");
      } finally {
        setLoading(false);
      }
    },
    [requestHeaders],
  );

  return {
    loading,
    error,
    models,
    validations,
    getModels,
    validateModels,
    saveModel,
    resetModels,
  };
}

export function useClaims() {
  const [claims, setClaims] = useState<Claim[]>([]);
  const [total, setTotal] = useState(0);
  const [evidence, setEvidence] = useState<EvidenceLink[]>([]);
  const [citations, setCitations] = useState<Citation[]>([]);
  const [chains, setChains] = useState<ClaimChain[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchClaims = useCallback(async (tenantId?: string) => {
    setLoading(true);
    setError(null);
    try {
      const params = tenantId
        ? `?tenant_id=${encodeURIComponent(tenantId)}`
        : "";
      const data = await fetchApi<ClaimsResponse>(
        `/provenance/claims${params}`,
      );
      setClaims(data.claims || []);
      setTotal(data.total || 0);
      return data;
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to load claims";
      setError(message);
      setClaims([]);
      setTotal(0);
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchClaimEvidence = useCallback(
    async (claimId: string, tenantId?: string) => {
      setError(null);
      try {
        const params = new URLSearchParams();
        if (tenantId) params.set("tenant_id", tenantId);
        const serializedParams = params.toString();
        const query = serializedParams ? `?${serializedParams}` : "";
        const data = await fetchApi<ClaimEvidenceResponse>(
          `/provenance/claims/${encodeURIComponent(claimId)}/evidence${query}`,
        );
        setEvidence(data.evidence || []);
        setCitations(data.citations || []);
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load evidence";
        setError(message);
        setEvidence([]);
        setCitations([]);
        return null;
      }
    },
    [],
  );

  const fetchClaimChains = useCallback(
    async (tenantId?: string, claimId?: string) => {
      setError(null);
      try {
        const params = new URLSearchParams();
        if (tenantId) params.set("tenant_id", tenantId);
        if (claimId) params.set("claim_id", claimId);
        const serializedParams = params.toString();
        const query = serializedParams ? `?${serializedParams}` : "";
        const data = await fetchApi<ClaimChainsResponse>(
          `/provenance/claim-chains${query}`,
        );
        setChains(data.chains || []);
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load claim chains";
        setError(message);
        setChains([]);
        return null;
      }
    },
    [],
  );

  return {
    claims,
    total,
    evidence,
    citations,
    chains,
    loading,
    error,
    fetchClaims,
    fetchClaimEvidence,
    fetchClaimChains,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// LLM PROVIDER PROFILES HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export interface StructuredOutputPayload {
  prompt: string;
  json_schema: Record<string, unknown>;
  max_output_tokens: number;
}

export interface StructuredOutputResponse {
  tenant_id: string;
  provider: string;
  model: string;
  output: Record<string, unknown>;
  validation: {
    schema_valid: boolean;
    output_valid: boolean;
    [key: string]: unknown;
  };
}

function tenantHeaders(tenantId: string): Record<string, string> {
  return { "X-Tenant-ID": tenantId };
}

export function useLlmProfiles(kind?: ProviderKind) {
  const { tenantId } = useTenant();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchProfiles = useCallback(
    async (
      kindOverride?: ProviderKind,
    ): Promise<LlmProfileListResponse | null> => {
      const resolvedKind = kindOverride ?? kind;
      setLoading(true);
      setError(null);
      try {
        const endpoint = resolvedKind
          ? `/v1/llm-profiles?kind=${resolvedKind}`
          : "/v1/llm-profiles";
        const data = await fetchApi<LlmProfileListResponse>(endpoint, {
          headers: tenantHeaders(tenantId),
        });
        return data;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load provider profiles";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId, kind],
  );

  const createProfile = useCallback(
    async (
      payload: LlmProfileCreatePayload,
    ): Promise<LlmProviderProfile | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<LlmProviderProfile>("/v1/llm-profiles", {
          method: "POST",
          headers: tenantHeaders(tenantId),
          body: JSON.stringify(payload),
        });
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to create profile";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const updateProfile = useCallback(
    async (
      id: string,
      payload: LlmProfileUpdatePayload,
    ): Promise<LlmProviderProfile | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<LlmProviderProfile>(
          `/v1/llm-profiles/${encodeURIComponent(id)}`,
          {
            method: "PATCH",
            headers: tenantHeaders(tenantId),
            body: JSON.stringify(payload),
          },
        );
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to update profile";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const deleteProfile = useCallback(
    async (
      id: string,
    ): Promise<{
      active_profile_id: string | null;
      deleted: boolean;
    } | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<{
          active_profile_id: string | null;
          deleted: boolean;
        }>(`/v1/llm-profiles/${encodeURIComponent(id)}`, {
          method: "DELETE",
          headers: tenantHeaders(tenantId),
        });
        return data ?? { active_profile_id: null, deleted: true };
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to delete profile";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const checkReadiness = useCallback(
    async (id: string): Promise<LlmProfileReadinessResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<LlmProfileReadinessResponse>(
          `/v1/llm-profiles/${encodeURIComponent(id)}/readiness`,
          {
            method: "POST",
            headers: tenantHeaders(tenantId),
            body: JSON.stringify({}),
          },
        );
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to check readiness";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const activateProfile = useCallback(
    async (id: string): Promise<LlmProviderProfile | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<LlmProviderProfile>(
          `/v1/llm-profiles/${encodeURIComponent(id)}/activate`,
          {
            method: "POST",
            headers: tenantHeaders(tenantId),
            body: JSON.stringify({}),
          },
        );
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to activate profile";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const generateStructuredOutput = useCallback(
    async (
      payload: StructuredOutputPayload,
      signal?: AbortSignal,
    ): Promise<StructuredOutputResponse | null> => {
      setError(null);
      try {
        const data = await fetchApi<StructuredOutputResponse>(
          "/v1/providers/structured-output",
          {
            method: "POST",
            headers: tenantHeaders(tenantId),
            body: JSON.stringify(payload),
            signal,
          },
        );
        return data;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to generate structured output";
        setError(message);
        return null;
      }
    },
    [tenantId],
  );

  const deactivateProfile = useCallback(
    async (id: string): Promise<LlmProviderProfile | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<LlmProviderProfile>(
          `/v1/llm-profiles/${encodeURIComponent(id)}/deactivate`,
          {
            method: "POST",
            headers: tenantHeaders(tenantId),
            body: JSON.stringify({}),
          },
        );
        return data;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to deactivate profile";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return {
    loading,
    error,
    fetchProfiles,
    createProfile,
    updateProfile,
    deleteProfile,
    checkReadiness,
    activateProfile,
    deactivateProfile,
    generateStructuredOutput,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
// OPERATIONAL GOVERNANCE / STATUS
// ═══════════════════════════════════════════════════════════════════════════════

export interface ProviderConfigOption {
  provider_name: string;
  status: string;
  selected: boolean;
  configuration: Record<string, unknown>;
  capabilities: Record<string, unknown>;
  readiness: Record<string, unknown>;
}

export interface ProviderConfigResponse {
  api_version: string;
  tenant_id: string;
  providers: Record<
    string,
    {
      selected: string;
      options: ProviderConfigOption[];
    }
  >;
  lifecycle_controls?: Record<string, boolean>;
}

export interface GovernanceCommandResponse {
  commands: string[];
  framework_commands: string[];
  tenant_id: string;
  subject_id: string;
  action_version: string;
  read_only_checks: boolean;
  shell_subprocess_invoked: boolean;
}

export interface GovernanceReportSummary {
  passed?: boolean;
  finding_count?: number;
  error_count?: number;
  warning_count?: number;
  message?: string;
  [key: string]: unknown;
}

export interface GovernanceFinding {
  severity?: string;
  code?: string;
  message?: string;
  resource?: string;
  [key: string]: unknown;
}

export interface GovernanceReportBody {
  command: string;
  status: string;
  tenant?: string;
  collection?: string | null;
  summary?: GovernanceReportSummary;
  findings?: GovernanceFinding[];
  dependencies?: Array<Record<string, unknown>>;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface GovernanceStoredReport {
  report_id?: string;
  tenant_id?: string;
  subject_id?: string;
  outcome?: string;
  created_at?: string;
  report?: GovernanceReportBody;
  action_version?: string;
  contract?: string;
  [key: string]: unknown;
}

export interface GovernanceReportResponse {
  report_id: string;
  tenant_id: string;
  subject_id: string;
  action_version: string;
  persisted: boolean;
  report: GovernanceReportBody;
}

export interface AdminWorkersResponse {
  api_version: string;
  workers_runtime: {
    status?: string;
    checked_at?: string;
    workers?: Array<Record<string, unknown>>;
    metadata?: Record<string, unknown>;
    errors?: Array<Record<string, unknown>>;
    [key: string]: unknown;
  };
}

export interface ApiInfoResponse {
  api_version?: string;
  rag_enabled?: boolean;
  database_url?: string;
  image_processing_mode?: string;
  supported_formats?: string[];
}

export interface RedactionPreviewResponse {
  tenant_id: string;
  subject_id: string;
  redacted: unknown;
  policy: Record<string, boolean>;
}

export interface OptionalOperationalStatusResponse {
  endpoint: string;
  mounted: boolean;
  status: number;
  request_id?: string | null;
  payload?: Record<string, unknown>;
  error?: string;
}

export interface DualPlatformPlatformsResponse {
  tenant_id: string;
  subject_id: string;
  enabled: boolean;
  platforms: string[];
}

export interface DualPlatformRunResponse {
  tenant_id: string;
  subject_id: string;
  result: Record<string, unknown>;
}

export interface DualPlatformRunPayload {
  tasks: Array<{
    task_id: string;
    platform: string;
    objective: string;
    payload?: Record<string, unknown>;
    metadata?: Record<string, unknown>;
  }>;
  metadata?: Record<string, unknown>;
}

export interface LangfuseReportResponse {
  tenant_id: string;
  subject_id: string;
  provider: string;
  report: Record<string, unknown>;
  network_checked: boolean;
  external_export_attempted: boolean;
}

export interface LangfuseExportPreviewPayload {
  payload_type: "trace" | "span" | "score" | "feedback";
  payload: Record<string, unknown>;
}

export interface LangfuseExportPreviewResponse {
  tenant_id: string;
  subject_id: string;
  provider: string;
  payload_type: string;
  configured: boolean;
  sdk_available: boolean;
  would_export: boolean;
  delivery_verified: boolean;
  network_checked: boolean;
  external_export_attempted: boolean;
  payload_hash: string;
  redacted_payload: unknown;
}

export interface WorkflowJob {
  job_id: string;
  tenant_id: string;
  workflow_name: string;
  status: string;
  active_step?: string | null;
  completed_steps?: string[];
  attempts?: Record<string, number>;
  error?: string | null;
  max_attempts?: number;
  terminal?: boolean;
  payload?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  checkpoint_version?: number;
  [key: string]: unknown;
}

export interface WorkflowStatusResponse {
  tenant_id: string;
  subject_id: string;
  status: Record<string, unknown>;
}

export interface WorkflowJobsResponse {
  tenant_id: string;
  subject_id: string;
  jobs?: WorkflowJob[];
  job?: WorkflowJob;
}

export interface VaultGovernancePolicyResponse {
  tenant_id: string;
  enabled: boolean;
  policy: Record<string, unknown>;
}

export interface VaultGovernanceReportPayload {
  source: "configured_vault" | "snapshot_export";
  collection?: string | null;
  materialize?: boolean;
  note_bundle?: {
    note?: string;
    summary?: string;
  } | null;
  rules?: {
    check_links?: boolean;
    check_frontmatter?: boolean;
    check_tags?: boolean;
    required_frontmatter?: string[] | null;
    forbidden_tags?: string[];
  };
}

export interface VaultGovernanceReportResponse {
  tenant_id: string;
  enabled: boolean;
  status?: string;
  source?: string;
  materialized?: Record<string, unknown> | null;
  vault?: Record<string, unknown>;
  report_id?: string;
  action_version?: string;
  persisted?: boolean;
  subject_id?: string;
  report: Record<string, unknown>;
}

export interface VaultGovernanceStoredReport {
  report_id: string;
  tenant_id?: string;
  subject_id?: string;
  outcome?: string;
  source?: string;
  persisted?: boolean;
  action_version?: string;
  created_at?: string;
  report?: Record<string, unknown>;
  request?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface VaultGovernanceHistoryResponse {
  reports: VaultGovernanceStoredReport[];
}

export interface DockerRuntimeResponse {
  api_version: string;
  managed: boolean;
  allowed_operations: string[];
  managed_roles: string[];
  docker_runtime: Record<string, unknown>;
}

export function useOperationalStatus() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { tenantId } = useTenant();

  const getWorkflowStatus = useCallback(
    async (verify = false): Promise<WorkflowStatusResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<WorkflowStatusResponse>(
          `/v1/workflows/status?verify=${verify ? "true" : "false"}`,
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load workflow status";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const listWorkflowJobs = useCallback(async (): Promise<
    WorkflowJob[] | null
  > => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchApi<WorkflowJobsResponse>(
        "/v1/workflows/jobs?limit=20",
        {
          headers: tenantRequestHeaders(tenantId),
        },
      );
      return data.jobs ?? [];
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to load workflow jobs";
      setError(message);
      return null;
    } finally {
      setLoading(false);
    }
  }, [tenantId]);

  const submitWorkflowJob = useCallback(
    async (payload: {
      workflow_name: string;
      steps: string[];
      payload: Record<string, unknown>;
      metadata?: Record<string, unknown>;
      job_id?: string;
      idempotency_key?: string;
    }): Promise<WorkflowJob | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<WorkflowJobsResponse>(
          "/v1/workflows/jobs",
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify(payload),
          },
        );
        return data.job ?? null;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to submit workflow job";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getWorkflowJob = useCallback(
    async (jobId: string): Promise<WorkflowJob | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<WorkflowJobsResponse>(
          `/v1/workflows/jobs/${encodeURIComponent(jobId)}`,
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
        return data.job ?? null;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load workflow job";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const decideWorkflowJob = useCallback(
    async (
      jobId: string,
      action: "cancel" | "retry",
      reason = "operator request",
    ): Promise<WorkflowJob | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<WorkflowJobsResponse>(
          `/v1/workflows/jobs/${encodeURIComponent(jobId)}/${action}`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body:
              action === "cancel"
                ? JSON.stringify({ reason })
                : JSON.stringify({}),
          },
        );
        return data.job ?? null;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : `Failed to ${action} workflow job`;
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getProviderConfig =
    useCallback(async (): Promise<ProviderConfigResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<ProviderConfigResponse>("/v1/providers/config", {
          headers: tenantRequestHeaders(tenantId),
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load provider config";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const getGovernanceCommands =
    useCallback(async (): Promise<GovernanceCommandResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<GovernanceCommandResponse>(
          "/v1/governance/commands",
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load governance commands";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const listGovernanceReports = useCallback(
    async (command?: string): Promise<GovernanceStoredReport[] | null> => {
      setLoading(true);
      setError(null);
      const suffix = command ? `?command=${encodeURIComponent(command)}` : "";
      try {
        const data = await fetchApi<{ reports: GovernanceStoredReport[] }>(
          `/v1/governance/reports${suffix}`,
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
        return data.reports;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load governance reports";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const runGovernanceReport = useCallback(
    async (
      command: string,
      options: { collection?: string; no_db?: boolean; probe?: boolean } = {},
    ): Promise<GovernanceReportResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<GovernanceReportResponse>(
          "/v1/governance/reports",
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify({ command, ...options }),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to run governance report";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const reloadGovernanceReport = useCallback(
    async (reportId: string): Promise<GovernanceStoredReport | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<{
          report: GovernanceStoredReport;
          reloaded: boolean;
        }>(`/v1/governance/reports/${encodeURIComponent(reportId)}`, {
          headers: tenantRequestHeaders(tenantId),
        });
        return data.report;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to reload governance report";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getWorkers =
    useCallback(async (): Promise<AdminWorkersResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AdminWorkersResponse>("/v1/admin/workers", {
          headers: tenantRequestHeaders(tenantId),
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load worker runtime";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const setWorkerDrain = useCallback(
    async (
      action: "drain" | "resume",
      role?: string,
    ): Promise<AdminWorkersResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<AdminWorkersResponse>(
          `/v1/admin/workers/${action}`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify({ role: role?.trim() || null }),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : `Failed to ${action} worker runtime`;
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const previewRedaction = useCallback(
    async (payload: unknown): Promise<RedactionPreviewResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<RedactionPreviewResponse>(
          "/v1/security/redaction/preview",
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify({ payload }),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to preview redaction";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getOptionalOperationalStatus = useCallback(
    async (endpoint: string): Promise<OptionalOperationalStatusResponse> => {
      try {
        const response = await fetch(resolveApiUrl(endpoint), {
          credentials: "include",
          headers: tenantRequestHeaders(tenantId),
        });
        const payload = await readJsonResponse<Record<string, unknown>>(
          response,
        ).catch(() => undefined);
        if (!response.ok) {
          return {
            endpoint,
            mounted: response.status !== 404,
            status: response.status,
            request_id: response.headers.get("x-request-id"),
            payload,
            error: apiErrorMessage(payload ?? {}, `HTTP ${response.status}`),
          };
        }
        return {
          endpoint,
          mounted: true,
          status: response.status,
          request_id: response.headers.get("x-request-id"),
          payload,
        };
      } catch (err) {
        return {
          endpoint,
          mounted: false,
          status: 0,
          error: err instanceof Error ? err.message : "Status request failed",
        };
      }
    },
    [tenantId],
  );

  const getDualPlatformPlatforms =
    useCallback(async (): Promise<DualPlatformPlatformsResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<DualPlatformPlatformsResponse>(
          "/v1/agents/dual-platform/platforms",
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load dual-platform status";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const runDualPlatform = useCallback(
    async (
      payload: DualPlatformRunPayload,
    ): Promise<DualPlatformRunResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<DualPlatformRunResponse>(
          "/v1/agents/dual-platform/runs",
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify(payload),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to run dual-platform task";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getLangfuseReport = useCallback(
    async (limit = 20): Promise<LangfuseReportResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<LangfuseReportResponse>(
          `/v1/observability/langfuse/report?limit=${encodeURIComponent(String(limit))}`,
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to load Langfuse report";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const previewLangfuseExport = useCallback(
    async (
      payload: LangfuseExportPreviewPayload,
    ): Promise<LangfuseExportPreviewResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<LangfuseExportPreviewResponse>(
          "/v1/observability/langfuse/export-preview",
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify(payload),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to preview Langfuse export";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getApiInfo = useCallback(async (): Promise<ApiInfoResponse | null> => {
    setLoading(true);
    setError(null);
    try {
      return await fetchApi<ApiInfoResponse>("/info", {
        headers: tenantRequestHeaders(tenantId),
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to load API info";
      setError(message);
      return null;
    } finally {
      setLoading(false);
    }
  }, [tenantId]);

  const getVaultGovernancePolicy =
    useCallback(async (): Promise<VaultGovernancePolicyResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<VaultGovernancePolicyResponse>(
          "/v1/vault-governance/policy",
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load vault governance policy";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const listVaultGovernanceReports = useCallback(async (): Promise<
    VaultGovernanceStoredReport[] | null
  > => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchApi<VaultGovernanceHistoryResponse>(
        "/v1/vault-governance/reports?limit=20",
        {
          headers: tenantRequestHeaders(tenantId),
        },
      );
      return data.reports ?? [];
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Failed to load vault governance reports";
      setError(message);
      return null;
    } finally {
      setLoading(false);
    }
  }, [tenantId]);

  const runVaultGovernanceReport = useCallback(
    async (
      payload: VaultGovernanceReportPayload,
    ): Promise<VaultGovernanceReportResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<VaultGovernanceReportResponse>(
          "/v1/vault-governance/reports",
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify(payload),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to run vault governance report";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const reloadVaultGovernanceReport = useCallback(
    async (reportId: string): Promise<VaultGovernanceStoredReport | null> => {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchApi<{
          report: VaultGovernanceStoredReport;
          reloaded: boolean;
        }>(`/v1/vault-governance/reports/${encodeURIComponent(reportId)}`, {
          headers: tenantRequestHeaders(tenantId),
        });
        return data.report;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to reload vault governance report";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  const getDockerRuntimeStatus =
    useCallback(async (): Promise<DockerRuntimeResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<DockerRuntimeResponse>(
          "/v1/admin/docker/status",
          {
            headers: tenantRequestHeaders(tenantId),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load Docker runtime status";
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    }, [tenantId]);

  const setDockerRuntimeDrain = useCallback(
    async (
      action: "drain" | "resume",
      role?: string,
    ): Promise<DockerRuntimeResponse | null> => {
      setLoading(true);
      setError(null);
      try {
        return await fetchApi<DockerRuntimeResponse>(
          `/v1/admin/docker/${action}`,
          {
            method: "POST",
            headers: tenantRequestHeaders(tenantId),
            body: JSON.stringify({ role: role?.trim() || null }),
          },
        );
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : `Failed to ${action} Docker runtime`;
        setError(message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [tenantId],
  );

  return {
    loading,
    error,
    getWorkflowStatus,
    listWorkflowJobs,
    submitWorkflowJob,
    getWorkflowJob,
    decideWorkflowJob,
    getProviderConfig,
    getGovernanceCommands,
    listGovernanceReports,
    runGovernanceReport,
    reloadGovernanceReport,
    getWorkers,
    setWorkerDrain,
    previewRedaction,
    getOptionalOperationalStatus,
    getDualPlatformPlatforms,
    runDualPlatform,
    getLangfuseReport,
    previewLangfuseExport,
    getApiInfo,
    getVaultGovernancePolicy,
    listVaultGovernanceReports,
    runVaultGovernanceReport,
    reloadVaultGovernanceReport,
    getDockerRuntimeStatus,
    setDockerRuntimeDrain,
  };
}
