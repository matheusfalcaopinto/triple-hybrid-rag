export interface ConfigParameter {
  value: unknown;
  category: string;
  type: "boolean" | "string" | "integer" | "float";
  description: string;
  min?: number;
  max?: number;
}

export interface ConfigResponse {
  config: Record<string, ConfigParameter>;
  categories: string[];
}

export interface IngestionJob {
  job_id: string;
  status: "pending" | "processing" | "completed" | "failed";
  file_name: string;
  progress: number;
  stages: Array<{
    name: string;
    status: string;
  }>;
  result?: {
    document_id: string;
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
    candidate_facts?: number;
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
  api_version?: string;
  trace_id?: string;
  answer?: string;
  answer_status?: string;
  generation_status?: string;
  verification_status?: string;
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
  title?: string;
  status: string;
  chunk_count: number;
  created_at?: string;
  has_file?: boolean;
  download_url?: string;
}

export interface Entity {
  id: string;
  name: string;
  entity_type: string;
  mention_count: number;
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

export interface ReviewQueueItem {
  fact_id: string;
  tenant_id: string;
  document_id: string | null;
  fact_text: string;
  subject: string;
  predicate: string;
  object_value: string;
  confidence: number;
  status: string;
  claim_ids: string[];
  metadata: Record<string, unknown>;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface AdminModelConfig {
  id: string;
  label: string;
  provider_kind: string;
  config_keys: string[];
  values: Record<string, unknown>;
  metadata: Record<string, unknown>;
  validation_status: "ready" | "needs_attention";
}

export interface AdminModelValidation {
  valid: boolean;
  errors: Record<string, string>;
  warnings: string[];
  connection_attempted: boolean;
  checked_without_lifecycle: boolean;
}

export interface ConfigAuditRecord {
  id: string;
  tenant_id: string;
  config_key: string;
  old_value: unknown;
  new_value: unknown;
  actor: string;
  set_at: string;
  expires_at?: string | null;
}

export type Page =
  | "dashboard"
  | "config"
  | "ingestion"
  | "retrieval"
  | "rag-studio"
  | "database"
  | "graph"
  | "analytics"
  | "pipeline"
  | "chat"
  | "memory"
  | "history"
  | "review"
  | "gpu"
  | "wizard"
  | "admin-models"
  | "admin-users"
  | "providers"
  | "claim-evidence"
  | "tenants"
  | "ontology-review"
  | "htmx"
  | "obsidian-vault"
  | "operations";

// ═══════════════════════════════════════════════════════════════════════════════
// LLM PROVIDER PROFILES
// ═══════════════════════════════════════════════════════════════════════════════

export type LlmProviderType =
  "openai_compatible" | "local_vrag" | "ollama" | "anthropic";
export type LlmReadinessStatus =
  "not_ready" | "degraded" | "checking" | "ready" | "failed";

export type ProviderKind = "llm" | "embedding" | "reranker" | "ocr";

export interface LlmProviderProfile {
  id: string;
  tenant_id: string;
  provider_type: LlmProviderType;
  provider_kind?: ProviderKind;
  display_name: string;
  base_url: string;
  model: string;
  config: Record<string, unknown>;
  has_api_key: boolean;
  secret_updated_at: string | null;
  is_active: boolean;
  readiness_status: LlmReadinessStatus;
  readiness_checked_at: string | null;
  dimensions?: number;
  task_query?: string;
  task_passage?: string;
  top_n?: number;
  created_at: string;
  updated_at: string;
}

export interface LlmProfileCatalog {
  provider_type: LlmProviderType;
  display_name: string;
  description: string;
  requires_api_key: boolean;
  default_base_url: string;
  default_model?: string;
  fields: string[];
}

export interface LlmProfileListResponse {
  api_version: string;
  tenant_id: string;
  active_profile_id: string | null;
  profiles: LlmProviderProfile[];
  catalog: Record<LlmProviderType, LlmProfileCatalog>;
  warnings: string[];
}

export interface LlmReadinessCondition {
  condition: string;
  status: boolean;
  detail?: string;
}

export interface LlmProfileReadinessResponse {
  profile_id: string;
  readiness_status: LlmReadinessStatus;
  readiness_checked_at: string;
  readiness: {
    ready: boolean;
    condition_status: Record<string, boolean>;
    conditions?: LlmReadinessCondition[];
    connection_attempted: boolean;
    warnings: string[];
  };
}

export interface LlmProfileCreatePayload {
  provider_type: LlmProviderType;
  provider_kind?: ProviderKind;
  display_name: string;
  base_url: string;
  model: string;
  config?: Record<string, unknown>;
  api_key?: string;
  dimensions?: number;
  task_query?: string;
  task_passage?: string;
  top_n?: number;
}

export interface LlmProfileUpdatePayload {
  display_name?: string;
  provider_type?: LlmProviderType;
  base_url?: string;
  model?: string;
  config?: Record<string, unknown>;
  api_key?: string;
  clear_api_key?: boolean;
  dimensions?: number;
  task_query?: string;
  task_passage?: string;
  top_n?: number;
}

export type ClaimStatus =
  "pending" | "review_required" | "approved" | "rejected" | "disputed";

export interface Claim {
  claim_id: string;
  tenant_id: string;
  text: string;
  status: ClaimStatus;
  confidence: number;
  subject: string;
  predicate: string;
  object_value: string;
  created_at: string | null;
  lifecycle_status: string;
}

export interface EvidenceLink {
  evidence_id: string;
  claim_id: string;
  document_id: string | null;
  chunk_id: string | null;
  quote_text: string;
  source_url: string | null;
  span_start: number | null;
  span_end: number | null;
  confidence: number;
  checksum: string | null;
  created_at: string | null;
}

export interface EvidenceItem {
  evidence_id?: string | null;
  document_id?: string | null;
  chunk_id?: string | null;
  quote_text: string;
  weight?: number;
}

export interface UserPublic {
  id: string;
  email: string;
  display_name: string | null;
  is_admin: boolean;
  created_at: string | null;
}

export interface TenantSummary {
  id: string;
  display_name: string;
  role: string;
}

export interface LoginResponse {
  session_id: string;
  user: UserPublic;
  tenants: TenantSummary[];
}

export interface UserWithTenants extends UserPublic {
  tenants: TenantSummary[];
}

export interface GraphPath {
  tenant_id?: string;
  node_ids?: string[];
  relation_ids?: string[];
  [key: string]: unknown;
}

export interface Citation {
  // Claim-provenance fields
  citation_id: string;
  claim_id: string;
  citation_label: string | null;
  text: string;
  evidence_id: string | null;
  source_document_id: string | null;
  source_chunk_id: string | null;
  page_number: number | null;
  created_at: string | null;
  // Query-response citation fields (optional)
  label?: string;
  document_id?: string | null;
  chunk_id?: string | null;
  quoted_text?: string;
  source_title?: string | null;
  evidence_links?: EvidenceItem[];
}

export type ClaimLinkType = "supports" | "contradicts" | "refines" | "replaces";

export interface ClaimChain {
  chain_id: string;
  claim_id: string;
  claim_text: string;
  related_claim_id: string | null;
  related_claim_text: string;
  link_type: ClaimLinkType;
  confidence: number;
  created_at: string | null;
}

export interface ClaimsResponse {
  claims: Claim[];
  total: number;
}

export interface ClaimEvidenceResponse {
  evidence: EvidenceLink[];
  citations: Citation[];
}

export interface ClaimChainsResponse {
  chains: ClaimChain[];
}
