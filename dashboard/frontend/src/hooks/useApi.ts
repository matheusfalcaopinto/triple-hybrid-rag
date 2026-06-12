/**
 * API Hooks for Triple-Hybrid-RAG Dashboard
 */

import { useCallback, useState } from "react";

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

import { API_BASE, readJsonResponse, resolveApiUrl } from "./apiUtils";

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
		document_id: string;
		file_type: string;
		pages: number;
		pages_ocr: number;
		parent_chunks: number;
		child_chunks: number;
		entities: number;
		relations: number;
	};
	error?: string;
	created_at: string;
	updated_at: string;
	entity_extraction_status?: string | null;
	entity_extraction_result?: {
		entities: number;
		mentions: number;
		relations: number;
		status: string;
		fallback: boolean;
		provider: string;
		extractor_id?: string;
		model_id?: string;
		warnings?: string[];
	} | null;
	entity_extraction_error?: string | null;
}

export interface SearchResult {
	chunk_id: string;
	document_id: string;
	text: string;
	parent_text?: string;
	lexical_score: number;
	semantic_score: number;
	graph_score: number;
	rrf_score: number;
	rerank_score?: number;
	final_score: number;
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

export async function fetchApi<T>(
	endpoint: string,
	options: RequestInit = {},
): Promise<T> {
	const response = await fetch(resolveApiUrl(endpoint), {
		...options,
		headers: {
			"Content-Type": "application/json",
			...(options.headers ?? {}),
		},
	});

	if (!response.ok) {
		const errorData = (await readJsonResponse<Record<string, unknown>>(response).catch(
			() => undefined,
		)) ?? {};
		const detail = errorData.detail;
		throw new Error(typeof detail === "string" ? detail : `HTTP ${response.status}`);
	}

	return (await readJsonResponse<T>(response)) as T;
}

// ═══════════════════════════════════════════════════════════════════════════════
// INGESTION HOOKS
// ═══════════════════════════════════════════════════════════════════════════════

export function useIngestion() {
	const [uploading, setUploading] = useState(false);
	const [error, setError] = useState<string | null>(null);

	const uploadFile = useCallback(
		async (file: File): Promise<{ job_id: string } | null> => {
			setUploading(true);
			setError(null);

			try {
				const formData = new FormData();
				formData.append("file", file);

				const response = await fetch(`${API_BASE}/ingest/upload`, {
					method: "POST",
					body: formData,
				});

				if (!response.ok) {
					const errorData = (await readJsonResponse<Record<string, unknown>>(response).catch(
						() => undefined,
					)) ?? {};
					throw new Error(
						typeof errorData.detail === "string"
							? errorData.detail
							: `Upload failed: ${response.status}`,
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
		[],
	);

	const getJobStatus = useCallback(
		async (jobId: string): Promise<IngestionJob | null> => {
			try {
				return await fetchApi<IngestionJob>(`/ingest/status/${jobId}`);
			} catch {
				return null;
			}
		},
		[],
	);

	const listJobs = useCallback(async (): Promise<IngestionJob[]> => {
		try {
			const response = await fetchApi<{ jobs: IngestionJob[] }>("/ingest/jobs");
			return response.jobs;
		} catch {
			return [];
		}
	}, []);

	return {
		uploading,
		error,
		uploadFile,
		getJobStatus,
		listJobs,
	};
}

// ═══════════════════════════════════════════════════════════════════════════════
// RETRIEVAL HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useRetrieval() {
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
				const data = await fetchApi<RetrievalResponse>("/retrieve", {
					method: "POST",
					body: JSON.stringify({
						query: queryText,
						tenant_id: options?.tenant_id || "default",
						collection: options?.collection || null,
						top_k: options?.top_k || null,
					}),
				});
				setState({ data, loading: false, error: null });
				return data;
			} catch (err) {
				const message = err instanceof Error ? err.message : "Query failed";
				setState({ data: null, loading: false, error: message });
				return null;
			}
		},
		[],
	);

	return {
		...state,
		query,
	};
}

// ═══════════════════════════════════════════════════════════════════════════════
// DATABASE HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useDatabase() {
	const [loading, setLoading] = useState(false);
	const { tenantId } = useTenant();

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

	const downloadDocument = useCallback(
		async (documentId: string, fileName?: string): Promise<boolean> => {
			try {
				const response = await fetch(resolveApiUrl(`/documents/${documentId}/download`), {
					headers: { "X-Tenant-ID": tenantId },
				});
				if (!response.ok) {
					return false;
				}
				const blob = await response.blob();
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
		downloadDocument,
	};
}

// ═══════════════════════════════════════════════════════════════════════════════
// CONFIG HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useConfig() {
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);

	const getConfig = useCallback(async (): Promise<{
		config: Record<string, ConfigItem>;
		categories: string[];
	} | null> => {
		setLoading(true);
		setError(null);
		try {
			return await fetchApi<{
				config: Record<string, ConfigItem>;
				categories: string[];
			}>("/config");
		} catch (err) {
			const message =
				err instanceof Error ? err.message : "Failed to load config";
			setError(message);
			return null;
		} finally {
			setLoading(false);
		}
	}, []);

	const updateConfig = useCallback(
		async (updates: Record<string, unknown>): Promise<boolean> => {
			setLoading(true);
			setError(null);
			try {
				await fetchApi("/config", {
					method: "POST",
					body: JSON.stringify({ updates }),
				});
				return true;
			} catch (err) {
				const message =
					err instanceof Error ? err.message : "Failed to update config";
				setError(message);
				return false;
			} finally {
				setLoading(false);
			}
		},
		[],
	);

	const reloadConfig = useCallback(async (): Promise<boolean> => {
		try {
			await fetchApi("/config/reload", { method: "POST" });
			return true;
		} catch {
			return false;
		}
	}, []);

	return {
		loading,
		error,
		getConfig,
		updateConfig,
		reloadConfig,
	};
}

// ═══════════════════════════════════════════════════════════════════════════════
// METRICS HOOK
// ═══════════════════════════════════════════════════════════════════════════════

export function useMetrics(tenantId = "default") {
	const [state, setState] = useState<UseFetchState<MetricsResponse>>({
		data: null,
		loading: false,
		error: null,
	});

	const fetchMetrics = useCallback(async () => {
		setState((s) => ({ ...s, loading: true, error: null }));
		try {
			const data = await fetchApi<MetricsResponse>("/metrics", {
				headers: { "X-Tenant-ID": tenantId },
			});
			setState({ data, loading: false, error: null });
			return data;
		} catch (err) {
			const message =
				err instanceof Error ? err.message : "Failed to load metrics";
			setState({ data: null, loading: false, error: message });
			return null;
		}
	}, [tenantId]);

	return {
		...state,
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

export function useGraph() {
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const { tenantId } = useTenant();

	const getGraphData = useCallback(
		async (limit?: number): Promise<GraphData | null> => {
			setLoading(true);
			setError(null);
			try {
				const queryParam = limit !== undefined ? `?limit=${limit}` : '';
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

export function useReviewQueue() {
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [items, setItems] = useState<ReviewQueueItem[]>([]);

	const getQueue = useCallback(async (tenantId?: string, subjectId?: string) => {
		setLoading(true);
		setError(null);
		try {
			const data = await fetchApi<ReviewQueueResponse>("/v1/review/queue", {
				headers: {
					...(tenantId ? { "X-Tenant-ID": tenantId } : {}),
					...(subjectId ? { "X-Subject-ID": subjectId } : {}),
				},
			});
			setItems(data.candidate_facts || []);
			return data;
		} catch (err: unknown) {
			setError(err instanceof Error ? err.message : "Failed to load review queue");
			setItems([]);
		} finally {
			setLoading(false);
		}
	}, []);

	const decide = useCallback(
		async (
			tenantId: string | undefined,
			subjectId: string | undefined,
			factId: string,
			decision: "approve" | "reject",
			reason?: string,
		) => {
			setLoading(true);
			setError(null);
			try {
				const data = await fetchApi<ReviewDecisionResponse>("/v1/review/decide", {
					method: "POST",
					headers: {
						...(tenantId ? { "X-Tenant-ID": tenantId } : {}),
						...(subjectId ? { "X-Subject-ID": subjectId } : {}),
					},
					body: JSON.stringify({ fact_id: factId, decision, reason }),
				});
				setItems((prev) => prev.filter((item) => item.fact_id !== factId));
				return data;
			} catch (err: unknown) {
				setError(
					err instanceof Error ? err.message : "Failed to submit decision",
				);
			} finally {
				setLoading(false);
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

	const requestHeaders = useCallback((tenantId?: string, subjectId?: string) => ({
		...(tenantId ? { "X-Tenant-ID": tenantId } : {}),
		...(subjectId ? { "X-Subject-ID": subjectId } : {}),
		"X-Subject-Roles": "admin",
	}), []);

	const getModels = useCallback(async (tenantId?: string, subjectId?: string) => {
		setLoading(true);
		setError(null);
		try {
			const data = await fetchApi<AdminModelsResponse>("/v1/admin/models", {
				headers: requestHeaders(tenantId, subjectId),
			});
			setModels(data.models || []);
			return data;
		} catch (err: unknown) {
			setError(err instanceof Error ? err.message : "Failed to load admin models");
			setModels([]);
		} finally {
			setLoading(false);
		}
	}, [requestHeaders]);

	const validateModels = useCallback(async (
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
			setError(err instanceof Error ? err.message : "Failed to validate admin models");
			setValidations([]);
		} finally {
			setLoading(false);
		}
	}, [requestHeaders]);

	const saveModel = useCallback(async (
		tenantId: string | undefined,
		subjectId: string | undefined,
		modelId: string,
		updates: Record<string, unknown>,
	) => {
		setLoading(true);
		setError(null);
		try {
			const data = await fetchApi<AdminModelSaveResponse>(`/v1/admin/models/${modelId}`, {
				method: "PUT",
				headers: requestHeaders(tenantId, subjectId),
				body: JSON.stringify({ updates }),
			});
			setModels(data.models || []);
			return data;
		} catch (err: unknown) {
			setError(err instanceof Error ? err.message : "Failed to save model");
		} finally {
			setLoading(false);
		}
	}, [requestHeaders]);

	const resetModels = useCallback(async (
		tenantId?: string,
		subjectId?: string,
		modelIds: string[] = [],
	) => {
		setLoading(true);
		setError(null);
		try {
			const data = await fetchApi<AdminModelResetResponse>("/v1/admin/models/reset", {
				method: "POST",
				headers: requestHeaders(tenantId, subjectId),
				body: JSON.stringify({ model_ids: modelIds }),
			});
			setModels(data.models || []);
			setValidations([]);
			return data;
		} catch (err: unknown) {
			setError(err instanceof Error ? err.message : "Failed to reset models");
		} finally {
			setLoading(false);
		}
	}, [requestHeaders]);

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

function tenantHeaders(tenantId: string): Record<string, string> {
	return { "X-Tenant-ID": tenantId };
}

export function useLlmProfiles(kind?: ProviderKind) {
	const { tenantId } = useTenant();
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);

	const fetchProfiles =
		useCallback(async (kindOverride?: ProviderKind): Promise<LlmProfileListResponse | null> => {
			const resolvedKind = kindOverride ?? kind;
			setLoading(true);
			setError(null);
			try {
				const endpoint = resolvedKind
					? `/v1/llm-profiles?kind=${resolvedKind}`
					: "/v1/llm-profiles";
				const data = await fetchApi<LlmProfileListResponse>(
					endpoint,
					{
						headers: tenantHeaders(tenantId),
					},
				);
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
		}, [tenantId, kind]);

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
	};
}
