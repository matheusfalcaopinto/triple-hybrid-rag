/**
 * TypeScript types matching backend Pydantic schemas
 */

// ============ Common ============

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  pages: number;
}

export interface MessageResponse {
  message: string;
  detail?: string;
}

// ============ Auth ============

export interface UserLogin {
  email: string;
  password: string;
}

export interface UserCreate {
  email: string;
  password: string;
  full_name?: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user?: User;
}

export interface User {
  id: string;
  email: string;
  display_name?: string;
  full_name?: string;
  is_active: boolean;
  is_superuser?: boolean;
  default_establishment_id?: string | null;
  created_at: string;
  updated_at?: string;
}

export interface UserWithEstablishments extends User {
  establishments: EstablishmentMembership[];
}

export type MemberRole = 'admin' | 'operator' | 'viewer';

export interface EstablishmentMembership {
  establishment_id: string;
  establishment_name: string;
  role: MemberRole;
}

export interface MeResponse {
  user: User;
  memberships: EstablishmentMembership[];
}

// ============ Establishments ============

export interface Establishment {
  id: string;
  name: string;
  slug?: string;
  timezone: string;
  locale?: string;
  settings?: Record<string, unknown>;
  is_active: boolean;
  subscription_tier?: string;
  subscription_status?: string;
  billing_plan?: string | null;
  billing_status?: string | null;
  created_at: string;
  updated_at?: string;
}

export interface EstablishmentCreate {
  name: string;
  slug?: string;
  timezone?: string;
  settings?: Record<string, unknown>;
}

export interface EstablishmentUpdate {
  name?: string;
  timezone?: string;
  settings?: Record<string, unknown>;
}

export interface EstablishmentWithStats extends Establishment {
  member_count?: number;
  agent_count?: number;
  monthly_cost?: number;
}

export interface PhoneNumber {
  id: string;
  e164: string;
  display_name?: string;
  is_active: boolean;
  routing_agent_id?: string;
  created_at: string;
}

// ============ Agents ============

export type AgentType = 'inbound' | 'outbound' | 'hybrid';
export type AgentStatus = 'draft' | 'active' | 'paused' | 'archived';

export interface Agent {
  id: string;
  establishment_id?: string;
  name: string;
  description?: string;
  agent_type?: AgentType;
  status?: AgentStatus;
  is_active?: boolean;
  active_version_id?: string;
  created_at: string;
  updated_at?: string;
}

export interface AgentCreate {
  name: string;
  description?: string;
  agent_type?: AgentType;
  establishment_id?: string;
}

export interface AgentUpdate {
  name?: string;
  description?: string;
  is_active?: boolean;
}

export interface AgentVersion {
  id: string;
  agent_id: string;
  name: string;
  status: 'draft' | 'published' | 'archived' | string;
  prompt: string;
  llm_config?: ModelConfig;
  model_config?: ModelConfig;
  tools_config: ToolsConfig;
  published_at?: string | null;
  created_at?: string | null;
}

export interface AgentTool {
  name: string;
  description: string;
  integration_id?: string;
  parameters: Record<string, unknown>;
}

export interface ModelConfig {
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number;
}

export interface ToolConfig {
  enabled: boolean;
  config?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface RuntimeToolsConfig {
  enabled?: boolean;
  allowlist?: string[] | null;
  writes_enabled: boolean;
  schema_hashes: Record<string, string>;
}

export interface ToolsConfig {
  email: ToolConfig;
  calendar: ToolConfig;
  whatsapp_messaging: ToolConfig;
  crm_lookup?: ToolConfig;
  crm_write?: ToolConfig;
  handoff?: ToolConfig;
  whatsapp_calling?: ToolConfig;
  runtime_tools: RuntimeToolsConfig;
}

export interface AgentVersionCreate {
  name: string;
  prompt: string;
  model?: Partial<ModelConfig>;
  tools?: Partial<ToolsConfig>;
}

export interface AgentVersionPublishResult {
  agent_id: string;
  active_version_id: string;
  previous_version_id?: string | null;
}

export interface AgentsListResponse {
  items: Agent[];
}

// ============ Runtimes ============

export type RuntimeStatus = 'pending' | 'starting' | 'running' | 'draining' | 'stopped' | 'error';

export interface Runtime {
  id: string;
  name: string;
  establishment_id: string;
  status: RuntimeStatus;
  container_name: string;
  base_url?: string;
  is_ready: boolean;
  ready_issues?: string[];
  active_calls: number;
  max_concurrent_calls: number;
  current_version?: string;
  last_health_check_at?: string;
  started_at?: string;
  stopped_at?: string;
  created_at: string;
  updated_at: string;
}

/** Platform-only provisioning selects the server profile; callers supply no overrides. */
export type RuntimeCreate = Record<string, never>;

export interface RuntimeUpdate {
  name?: string;
  max_concurrent_calls?: number;
}

// ============ Calls ============

export type CallDirection = 'inbound' | 'outbound';
export type CallProvider = 'twilio' | 'meta' | 'fake';
export type CallChannel = 'pstn' | 'whatsapp' | 'browser';
export type CallStatus =
  | 'queued'
  | 'ringing'
  | 'in_progress'
  | 'completed'
  | 'failed'
  | 'busy'
  | 'no_answer'
  | 'cancelled';

export interface Call {
  id: string;
  call_id?: string;
  product_call_id?: string;
  engine_call_id?: string;
  provider?: CallProvider | string;
  channel?: CallChannel | string;
  provider_call_sid?: string;
  establishment_id: string;
  agent_id?: string;
  agent_version_id?: string;
  runtime_id?: string;
  external_id?: string;
  direction: CallDirection;
  status: CallStatus;
  from_number: string;
  to_number: string;
  from_e164?: string;
  to_e164?: string;
  started_at?: string;
  answered_at?: string;
  ended_at?: string;
  duration_seconds?: number;
  cost?: number;
  sentiment_score?: number;
  sentiment_label?: 'positive' | 'neutral' | 'negative';
  summary?: string;
  outcome?: string;
  hangup_by?: string;
  final_status?: string;
  artifacts?: {
    transcript: 'available' | 'disabled' | 'failed' | 'pending' | string;
    recording: 'available' | 'disabled' | 'failed' | 'pending' | string;
    post_call: 'available' | 'disabled' | 'failed' | 'pending' | string;
  };
  metadata: Record<string, unknown>;
  created_at?: string;
  updated_at?: string;
}

export interface CallWithDetails extends Call {
  agent_name?: string;
  transcript_count: number;
  has_recording: boolean;
}

export interface CallTranscriptSegment {
  id: string;
  segment_id?: string;
  call_id: string;
  speaker: 'agent' | 'caller' | 'customer' | 'system';
  text: string;
  start_time: number;
  end_time: number;
  started_at?: string;
  ended_at?: string;
  confidence?: number;
  created_at?: string;
}

export interface CallRecording {
  id: string;
  call_id: string;
  status?: 'available' | 'disabled' | 'failed' | 'pending' | string;
  url?: string;
  recording_url?: string;
  content_type?: string;
  duration_seconds?: number;
  format?: string;
  size_bytes?: number;
  created_at?: string;
}

export interface CallFilters {
  establishment_id?: string;
  status?: CallStatus;
  direction?: CallDirection;
  agent_id?: string;
  date_from?: string;
  date_to?: string;
  search?: string;
}

// ============ Leads ============

export type LeadStatus =
  | 'new'
  | 'contacted'
  | 'qualified'
  | 'converted'
  | 'not_interested'
  | 'invalid'
  | 'do_not_call';

export interface Lead {
  id: string;
  establishment_id: string;
  phone_e164: string;
  name?: string;
  email?: string;
  status: LeadStatus;
  source?: string;
  custom_fields?: Record<string, unknown> | null;
  notes?: string | null;
  last_contacted_at?: string | null;
  total_calls: number;
  created_at?: string | null;
}

export interface LeadCreate {
  phone_e164: string;
  name?: string;
  email?: string;
  source?: string;
  custom_fields?: Record<string, unknown> | null;
  notes?: string | null;
}

export interface LeadUpdate {
  name?: string;
  email?: string;
  status?: LeadStatus;
  custom_fields?: Record<string, unknown> | null;
  notes?: string | null;
}

export interface LeadImportResult {
  job_id: string;
  status: string;
}

export interface LeadsListResponse {
  items: Lead[];
  total?: number | null;
  cursor?: string | null;
}

// ============ Campaigns ============

export type CampaignStatus = 'draft' | 'scheduled' | 'running' | 'paused' | 'completed' | 'cancelled';

export interface Campaign {
  id: string;
  establishment_id: string;
  name: string;
  agent_id: string;
  agent_version_id?: string | null;
  provider: CallProvider;
  channel: CallChannel;
  profile_id?: string | null;
  from_e164?: string | null;
  status: CampaignStatus;
  schedule: CampaignSchedule;
  pace_config: CampaignPace;
  lead_filter?: Record<string, unknown> | null;
  total_leads: number;
  leads_contacted: number;
  leads_completed: number;
  started_at?: string | null;
  completed_at?: string | null;
  created_at?: string | null;
}

export interface CampaignSchedule {
  days: string[];
  start: string;
  end: string;
  timezone: string;
}

export interface CampaignPace {
  calls_per_minute: number;
  max_concurrent: number;
}

export interface CampaignCreate {
  name: string;
  agent_id: string;
  agent_version_id?: string;
  provider?: CallProvider;
  channel?: CallChannel;
  profile_id?: string;
  from_e164?: string;
  lead_filter?: Record<string, unknown>;
  pace?: Partial<CampaignPace>;
  schedule?: Partial<CampaignSchedule>;
  establishment_id?: string;
}

export interface CampaignUpdate {
  name?: string;
  provider?: CallProvider;
  channel?: CallChannel;
  profile_id?: string;
  from_e164?: string;
  lead_filter?: Record<string, unknown>;
  pace?: Partial<CampaignPace>;
  schedule?: Partial<CampaignSchedule>;
}

export interface CampaignStats {
  total_leads: number;
  leads_contacted: number;
  leads_completed: number;
  success_rate: number;
}

// ============ Dashboard ============

export interface DashboardKPI {
  label: string;
  value: string | number;
  trend?: string;
  trend_label?: string;
  trend_direction?: 'up' | 'down' | 'neutral';
}

export interface DashboardKPIValue {
  value: number;
  change?: number | null;
  trend?: 'up' | 'down' | 'stable' | string | null;
}

export interface DashboardKPIsResponse {
  total_calls: DashboardKPIValue;
  active_calls: DashboardKPIValue;
  avg_call_duration: DashboardKPIValue;
  calls_per_day: DashboardKPIValue;
  conversion_rate?: DashboardKPIValue | null;
  sentiment_score?: DashboardKPIValue | null;
  period_start: string;
  period_end: string;
}

export interface DashboardMetrics {
  kpis: DashboardKPI[];
  call_volume_24h: TimeSeriesPoint[];
  agent_utilization: AgentUtilization[];
  recent_activity: ActivityItem[];
}

export interface TimeSeriesPoint {
  timestamp: string;
  value: number;
  label?: string;
}

export interface AgentUtilization {
  agent_id: string;
  agent_name: string;
  status: 'online' | 'calling' | 'paused' | 'offline';
  calls_today: number;
  utilization_percent: number;
}

export interface ActivityItem {
  id: string;
  type: 'call_completed' | 'call_started' | 'agent_deployed' | 'lead_qualified' | 'alert';
  message: string;
  timestamp: string;
  metadata?: Record<string, unknown>;
}

export interface Alert {
  id: string;
  severity: 'info' | 'warning' | 'error' | 'critical';
  title: string;
  message: string;
  is_read: boolean;
  created_at: string;
}

// ============ Reports ============

export interface ReportFilters {
  establishment_id?: string;
  date_from?: string;
  date_to?: string;
  days?: number;
  limit?: number;
  agent_ids?: string[];
  granularity?: 'hour' | 'day' | 'week' | 'month';
}

export interface OperationalReport {
  period_start: string;
  period_end: string;
  total_calls: number;
  completed_calls: number;
  failed_calls: number;
  by_status: Record<string, number>;
  handoffs: Record<string, number>;
  tools: Array<{ tool_name: string; total: number; failed: number; avg_duration_ms: number }>;
  by_channel: Record<string, number>;
  by_provider: Record<string, number>;
  by_campaign: Record<string, number>;
}

export interface CallVolumeReport {
  data: TimeSeriesPoint[];
  total_calls: number;
  total_duration_minutes: number;
  average_duration_seconds: number;
}

export interface CostReport {
  data: TimeSeriesPoint[];
  total_cost: number;
  cost_per_call: number;
  cost_by_agent: { agent_id: string; agent_name: string; cost: number }[];
}

export interface PerformanceReport {
  success_rate: number;
  average_handle_time: number;
  first_call_resolution: number;
  sentiment_breakdown: { positive: number; neutral: number; negative: number };
}

// ============ Integrations ============

export type IntegrationType = 'calendar' | 'crm' | 'voice' | 'llm' | 'sms' | 'email' | 'webhook';

export interface Integration {
  id: string;
  name: string;
  type: IntegrationType | string;
  description?: string | null;
  icon_url?: string | null;
  category: string;
  auth_type: 'oauth2' | 'api_key' | 'basic' | string;
  is_active: boolean;
}

export interface IntegrationConnection {
  id: string;
  establishment_id: string;
  integration_id: string;
  integration_type?: string | null;
  display_name: string;
  status: string;
  is_enabled: boolean;
  last_used_at?: string | null;
  last_error?: string | null;
  created_at?: string | null;
}

export interface IntegrationConnectionCreate {
  type: string;
  display_name: string;
  auth?: Record<string, unknown>;
}

// ============ SSE Events ============

export interface SSEEvent<T = unknown> {
  type: string;
  data: T;
  timestamp: string;
}

export interface CallStartedEvent {
  call_id: string;
  from_number: string;
  to_number: string;
  agent_id?: string;
  direction: CallDirection;
}

export interface CallEndedEvent {
  call_id: string;
  duration_seconds: number;
  status: CallStatus;
  outcome?: string;
}

export interface TranscriptEvent {
  call_id: string;
  segment: CallTranscriptSegment;
}

export interface MetricUpdatedEvent {
  metric: string;
  value: unknown;
}

// ============ API Keys ============

export type APIKeyScope = 'calls' | 'agents' | 'leads' | 'campaigns' | 'reports' | 'admin';

export interface APIKey {
  id: string;
  establishment_id?: string;
  name: string;
  prefix?: string;  // First characters of the key for identification
  key_prefix?: string;
  status?: string;
  scopes: APIKeyScope[];
  rate_limit?: number;  // Requests per minute
  rate_limit_per_minute?: number;
  last_used_at?: string;
  expires_at?: string;
  created_at?: string;
  is_active?: boolean;
}

export interface APIKeyCreate {
  name: string;
  scopes: APIKeyScope[];
  rate_limit?: number;
  expires_in_days?: number;
}

export interface APIKeyCreated extends APIKey {
  key: string;  // Full key, only shown once at creation
}
