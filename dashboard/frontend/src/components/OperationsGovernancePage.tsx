import { useCallback, useEffect, useMemo, useState } from 'react';

import { useConfig, useOperationalStatus } from '../hooks/useApi';
import type {
    AdminWorkersResponse,
    ConfigItem,
    GovernanceCommandResponse,
    GovernanceReportResponse,
    GovernanceStoredReport,
    OptionalOperationalStatusResponse,
    ProviderConfigResponse,
    RedactionPreviewResponse,
    DualPlatformPlatformsResponse,
    DualPlatformRunResponse,
    LangfuseExportPreviewResponse,
    LangfuseReportResponse,
    DockerRuntimeResponse,
    VaultGovernancePolicyResponse,
    VaultGovernanceReportResponse,
    VaultGovernanceStoredReport,
    WorkflowJob,
} from '../hooks/useApi';
import { resolveApiUrl, tenantRequestHeaders } from '../hooks/apiUtils';
import { useTenant } from '../context/useTenant';

const GOVERNANCE_COMMAND_LABELS: Record<string, string> = {
    doctor: 'Doctor',
    lint: 'Governance lint',
    'graph-check': 'Graph integrity',
    'provenance-check': 'Provenance integrity',
};

const WATCHED_CONFIG_KEYS = [
    'rag_mcp_enabled',
    'rag_mcp_transport',
    'rag_mcp_http_enabled',
    'rag_mcp_http_path',
    'rag_mcp_max_top_k',
    'rag_mcp_max_chunk_bytes',
    'rag_mcp_max_multi_get_count',
    'rag_mcp_max_graph_depth',
    'rag_mcp_max_graph_nodes',
    'rag_mcp_max_graph_edges',
    'rag_mcp_timeout_ms',
    'rag_mcp_max_response_bytes',
    'rag_llm_cost_routing_enabled',
    'rag_llm_cheap_model',
    'rag_llm_expensive_model',
    'rag_llm_cost_route_overrides',
    'rag_budget_llm_max_output_tokens',
    'rag_answer_streaming_enabled',
    'rag_budget_enforcer_enabled',
    'rag_budget_max_tokens_per_session',
    'rag_budget_max_cost_per_session',
    'rag_runtime_provider_timeout_ms',
    'rag_runtime_max_llm_calls',
    'rag_runtime_max_api_calls',
    'rag_runtime_max_latency_ms',
    'rag_runtime_audit_trail_enabled',
    'rag_vault_governance_enabled',
    'rag_observability_provider',
    'rag_retrieval_observability_export_enabled',
    'rag_retrieval_observability_export_sinks',
    'rag_retrieval_observability_export_service_name',
    'rag_retrieval_observability_export_environment',
    'langfuse_host',
    'langfuse_timeout',
    'langfuse_batch_size',
    'langfuse_flush_at',
    'langfuse_flush_interval',
] as const;

type SaveState = { type: 'success' | 'error'; text: string } | null;

function asRecord(value: unknown): Record<string, unknown> {
    return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function scalarText(value: unknown): string {
    if (value === null || value === undefined || value === '') return 'not configured';
    if (typeof value === 'boolean') return value ? 'enabled' : 'disabled';
    if (typeof value === 'number') return String(value);
    if (typeof value === 'string') return value;
    return JSON.stringify(value);
}

function badgeClass(value: unknown): string {
    if (value === true || value === 'ready' || value === 'healthy' || value === 'pass' || value === 'enabled') return 'badge-success';
    if (value === false || value === 'failed' || value === 'fail' || value === 'unhealthy' || value === 'disabled') return 'badge-error';
    return 'badge-warning';
}

function reportFromStored(report: GovernanceStoredReport | null): GovernanceStoredReport['report'] | null {
    return report?.report && typeof report.report === 'object' ? report.report : null;
}

function reportStatus(report: GovernanceStoredReport | GovernanceReportResponse | null): string {
    if (!report) return 'not run';
    const body = 'report' in report ? report.report : null;
    if (body && typeof body === 'object' && typeof body.status === 'string') return body.status;
    if ('outcome' in report && typeof report.outcome === 'string') return report.outcome;
    return 'unknown';
}

function configValue(config: Record<string, ConfigItem>, key: string): unknown {
    return config[key]?.value;
}

function optionalText(config: Record<string, ConfigItem>, key: string): string {
    if (!(key in config)) return 'not exposed by /api/config';
    return scalarText(configValue(config, key));
}

function editableValue(item: ConfigItem | undefined): string | boolean | number {
    if (!item) return '';
    if (typeof item.value === 'boolean') return item.value;
    if (typeof item.value === 'number') return item.value;
    if (typeof item.value === 'string') return item.value;
    return JSON.stringify(item.value ?? '');
}

function parseConfigInput(item: ConfigItem | undefined, value: string | boolean): unknown {
    if (!item) return value;
    if (item.type === 'boolean') return Boolean(value);
    if (item.type === 'integer') return Number.parseInt(String(value), 10);
    if (item.type === 'float') return Number.parseFloat(String(value));
    if (item.type === 'array') {
        return String(value).split(',').map((entry) => entry.trim()).filter(Boolean);
    }
    return value;
}

function renderDetails(data: Record<string, unknown>, keys: string[]) {
    return (
        <dl className="ops-detail-grid">
            {keys.map((key) => (
                <div key={key}>
                    <dt>{key.replaceAll('_', ' ')}</dt>
                    <dd>{scalarText(data[key])}</dd>
                </div>
            ))}
        </dl>
    );
}

function statusPayload(status: OptionalOperationalStatusResponse | null): Record<string, unknown> {
    if (!status) return {};
    return {
        endpoint: status.endpoint,
        mounted: status.mounted,
        status: status.status || 'not reachable',
        request_id: status.request_id ?? 'not observed',
        error: status.error ?? null,
        ...asRecord(status.payload),
    };
}

function selectedProviderOption(providerConfig: ProviderConfigResponse | null, kind: string) {
    const provider = providerConfig?.providers?.[kind];
    if (!provider) return null;
    return provider.options.find((option) => option.selected) ?? provider.options.find((option) => option.provider_name === provider.selected) ?? provider.options[0] ?? null;
}

type DualPlatformRow = { platform: string; taskId: string; status: string; error: string; success: boolean | null };

function dualPlatformStatus(record: Record<string, unknown>, fallback: unknown): string {
    if (typeof record.status === 'string' && record.status.trim()) return record.status;
    if (record.success === true) return 'completed';
    if (record.success === false) return 'failed';
    if (fallback === true) return 'completed';
    if (fallback === false) return 'failed';
    return scalarText(fallback);
}

function dualPlatformError(record: Record<string, unknown>): string {
    if (typeof record.error === 'string' && record.error.trim()) return record.error;
    if (record.success === false) return 'not reported';
    return 'not configured';
}

function platformRows(result: DualPlatformRunResponse | null): DualPlatformRow[] {
    const body = asRecord(result?.result);
    const rows: DualPlatformRow[] = [];
    const canonicalResults = body.results;
    if (Array.isArray(canonicalResults)) {
        for (const item of canonicalResults) {
            const record = asRecord(item);
            rows.push({
                platform: scalarText(record.platform),
                taskId: scalarText(record.task_id),
                status: dualPlatformStatus(record, body.success),
                error: dualPlatformError(record),
                success: typeof record.success === 'boolean' ? record.success : null,
            });
        }
        return rows;
    }

    const legacyTasks = Array.isArray(body.tasks) ? body.tasks : [];
    for (const task of legacyTasks) {
        const record = asRecord(task);
        rows.push({
            platform: scalarText(record.platform),
            taskId: scalarText(record.task_id),
            status: dualPlatformStatus(record, body.status ?? body.success),
            error: dualPlatformError(record),
            success: typeof record.success === 'boolean' ? record.success : null,
        });
    }

    const legacyMap = asRecord(canonicalResults);
    for (const [platform, value] of Object.entries(legacyMap)) {
        if (rows.some((row) => row.platform === platform)) continue;
        const record = asRecord(value);
        rows.push({
            platform,
            taskId: scalarText(record.task_id),
            status: dualPlatformStatus(record, body.status ?? body.success),
            error: dualPlatformError(record),
            success: typeof record.success === 'boolean' ? record.success : null,
        });
    }

    const legacyPlatforms = Array.isArray(body.platforms) ? body.platforms : [];
    for (const platform of legacyPlatforms) {
        const name = scalarText(platform);
        if (rows.some((row) => row.platform === name)) continue;
        rows.push({
            platform: name,
            taskId: 'not reported',
            status: dualPlatformStatus({}, body.status ?? body.success),
            error: 'not configured',
            success: typeof body.success === 'boolean' ? body.success : null,
        });
    }
    return rows;
}

function hasPlatformFailure(result: DualPlatformRunResponse | null, rows: DualPlatformRow[]): boolean {
    const body = asRecord(result?.result);
    if (body.success === false) return true;
    if (rows.length === 0) return true;
    if ('results' in body && !Array.isArray(body.results) && Object.keys(asRecord(body.results)).length === 0) return true;
    return rows.some((row) => {
        const status = row.status.toLowerCase();
        const error = row.error.toLowerCase();
        return row.success === false || status.includes('fail') || status.includes('error') || (error !== 'not configured' && error !== '');
    });
}

export function OperationsGovernancePage() {
    const { tenantId } = useTenant();
    const { getConfig, updateConfig } = useConfig();
    const {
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
    } = useOperationalStatus();

    const [config, setConfig] = useState<Record<string, ConfigItem>>({});
    const [providerConfig, setProviderConfig] = useState<ProviderConfigResponse | null>(null);
    const [commands, setCommands] = useState<GovernanceCommandResponse | null>(null);
    const [reports, setReports] = useState<GovernanceStoredReport[]>([]);
    const [selectedCommand, setSelectedCommand] = useState<string>('lint');
    const [selectedReport, setSelectedReport] = useState<GovernanceStoredReport | null>(null);
    const [collection, setCollection] = useState('general');
    const [probe, setProbe] = useState(false);
    const [noDb, setNoDb] = useState(false);
    const [workers, setWorkers] = useState<AdminWorkersResponse | null>(null);
    const [workerRole, setWorkerRole] = useState('');
    const [apiInfo, setApiInfo] = useState<Record<string, unknown> | null>(null);
    const [requestProbe, setRequestProbe] = useState<{ ok: boolean; requestId: string | null; status: number | null; error?: string } | null>(null);
    const [pendingSettings, setPendingSettings] = useState<Record<string, unknown>>({});
    const [message, setMessage] = useState<SaveState>(null);
    const [redactionInput, setRedactionInput] = useState(`{
  "api_key": "sk-test-redaction-fixture",
  "path": "/home/example/private.txt",
  "note": "tenant safe preview"
}`);
    const [redactionResult, setRedactionResult] = useState<RedactionPreviewResponse | null>(null);
    const [redactionError, setRedactionError] = useState<string | null>(null);
    const [workflowStatus, setWorkflowStatus] = useState<Record<string, unknown> | null>(null);
    const [workflowJobs, setWorkflowJobs] = useState<WorkflowJob[]>([]);
    const [selectedWorkflowJob, setSelectedWorkflowJob] = useState<WorkflowJob | null>(null);
    const [workflowName, setWorkflowName] = useState('cold_path');
    const [workflowSteps, setWorkflowSteps] = useState('execute');
    const [workflowPayload, setWorkflowPayload] = useState('{}');
    const [workflowReason, setWorkflowReason] = useState('operator request');
    const [mcpStatus, setMcpStatus] = useState<OptionalOperationalStatusResponse | null>(null);
    const [tlsStatus, setTlsStatus] = useState<OptionalOperationalStatusResponse | null>(null);
    const [rateLimitStatus, setRateLimitStatus] = useState<OptionalOperationalStatusResponse | null>(null);
    const [langfuseStatus, setLangfuseStatus] = useState<OptionalOperationalStatusResponse | null>(null);
    const [langfuseReport, setLangfuseReport] = useState<LangfuseReportResponse | null>(null);
    const [langfusePreview, setLangfusePreview] = useState<LangfuseExportPreviewResponse | null>(null);
    const [langfusePayload, setLangfusePayload] = useState(`{
  "trace_id": "trace-demo",
  "input": "safe preview",
  "api_key": "sk-test-langfuse-preview"
}`);
    const [langfuseError, setLangfuseError] = useState<string | null>(null);
    const [dualPlatform, setDualPlatform] = useState<DualPlatformPlatformsResponse | null>(null);
    const [dualPlatformResult, setDualPlatformResult] = useState<DualPlatformRunResponse | null>(null);
    const [dualPlatformObjective, setDualPlatformObjective] = useState('Inspect the current tenant operation state without external side effects.');
    const [selectedDualPlatforms, setSelectedDualPlatforms] = useState<string[]>([]);
    const [vaultPolicy, setVaultPolicy] = useState<VaultGovernancePolicyResponse | null>(null);
    const [vaultReport, setVaultReport] = useState<VaultGovernanceReportResponse | null>(null);
    const [vaultReports, setVaultReports] = useState<VaultGovernanceStoredReport[]>([]);
    const [selectedVaultReport, setSelectedVaultReport] = useState<VaultGovernanceStoredReport | null>(null);
    const [vaultSource, setVaultSource] = useState<'configured_vault' | 'snapshot_export'>('configured_vault');
    const [vaultMaterialize, setVaultMaterialize] = useState(false);
    const [vaultRequiredFrontmatter, setVaultRequiredFrontmatter] = useState('tenant_id, source');
    const [vaultForbiddenTags, setVaultForbiddenTags] = useState('needs-review');
    const [dockerRuntime, setDockerRuntime] = useState<DockerRuntimeResponse | null>(null);
    const [dockerRole, setDockerRole] = useState('');

    const availableCommands = commands?.commands ?? [];
    const selectedReportBody = reportFromStored(selectedReport);
    const workerRuntime = workers?.workers_runtime ? asRecord(workers.workers_runtime) : {};
    const workerMetadata = asRecord(workerRuntime.metadata);
    const observabilityOption = selectedProviderOption(providerConfig, 'observability');
    const observabilityReadiness = asRecord(observabilityOption?.readiness);
    const observabilityConfig = asRecord(observabilityOption?.configuration);
    const providerRows = useMemo(() => {
        const rows: Array<{ kind: string; selected: string; status: string; readiness: string; endpoint: string; model: string }> = [];
        for (const [kind, value] of Object.entries(providerConfig?.providers ?? {})) {
            const selected = value.selected;
            const option = value.options.find((item) => item.selected) ?? value.options.find((item) => item.provider_name === selected);
            const readiness = asRecord(option?.readiness);
            const configuration = asRecord(option?.configuration);
            rows.push({
                kind,
                selected,
                status: String(option?.status ?? readiness.status ?? 'unknown'),
                readiness: String(readiness.status ?? 'not_checked'),
                endpoint: scalarText(configuration.endpoint_url),
                model: scalarText(configuration.model),
            });
        }
        return rows;
    }, [providerConfig]);

    const loadAll = useCallback(async () => {
        const [
            configData,
            providerData,
            commandData,
            reportData,
            workersData,
            infoData,
            workflowStatusData,
            workflowJobsData,
            mcpStatusData,
            tlsStatusData,
            rateLimitStatusData,
            langfuseStatusData,
            dualPlatformData,
            vaultPolicyData,
            vaultReportsData,
            dockerRuntimeData,
        ] = await Promise.all([
            getConfig(),
            getProviderConfig(),
            getGovernanceCommands(),
            listGovernanceReports(),
            getWorkers(),
            getApiInfo(),
            getWorkflowStatus(true),
            listWorkflowJobs(),
            getOptionalOperationalStatus('/v1/mcp/status'),
            getOptionalOperationalStatus('/v1/security/tls/status'),
            getOptionalOperationalStatus('/v1/admin/rate-limit/status'),
            getOptionalOperationalStatus('/v1/observability/langfuse/status'),
            getDualPlatformPlatforms(),
            getVaultGovernancePolicy(),
            listVaultGovernanceReports(),
            getDockerRuntimeStatus(),
        ]);
        if (configData) setConfig(configData.config);
        if (providerData) setProviderConfig(providerData);
        if (commandData) {
            setCommands(commandData);
            if (!commandData.commands.includes(selectedCommand) && commandData.commands.length > 0) {
                setSelectedCommand(commandData.commands[0]);
            }
        }
        if (reportData) {
            setReports(reportData);
            setSelectedReport((current) => current ?? reportData[0] ?? null);
        }
        if (workersData) setWorkers(workersData);
        if (infoData) setApiInfo(infoData as Record<string, unknown>);
        if (workflowStatusData) setWorkflowStatus(workflowStatusData.status);
        if (workflowJobsData) {
            setWorkflowJobs(workflowJobsData);
            setSelectedWorkflowJob((current) => current ?? workflowJobsData[0] ?? null);
        }
        setMcpStatus(mcpStatusData);
        setTlsStatus(tlsStatusData);
        setRateLimitStatus(rateLimitStatusData);
        setLangfuseStatus(langfuseStatusData);
        if (dualPlatformData) {
            setDualPlatform(dualPlatformData);
            setSelectedDualPlatforms((current) => {
                const available = dualPlatformData.platforms ?? [];
                const retained = current.filter((platform) => available.includes(platform));
                return retained.length > 0 ? retained : available.slice(0, 1);
            });
        }
        if (vaultPolicyData) setVaultPolicy(vaultPolicyData);
        if (vaultReportsData) {
            setVaultReports(vaultReportsData);
            setSelectedVaultReport((current) => current ?? vaultReportsData[0] ?? null);
        }
        if (dockerRuntimeData) setDockerRuntime(dockerRuntimeData);
    }, [getApiInfo, getConfig, getDockerRuntimeStatus, getDualPlatformPlatforms, getGovernanceCommands, getOptionalOperationalStatus, getProviderConfig, getVaultGovernancePolicy, getWorkers, getWorkflowStatus, listGovernanceReports, listVaultGovernanceReports, listWorkflowJobs, selectedCommand]);

    const probeRequestId = useCallback(async () => {
        try {
            const response = await fetch(resolveApiUrl('/health'), {
                credentials: 'include',
                headers: tenantRequestHeaders(tenantId),
            });
            setRequestProbe({
                ok: response.ok,
                requestId: response.headers.get('x-request-id'),
                status: response.status,
            });
        } catch (err) {
            setRequestProbe({
                ok: false,
                requestId: null,
                status: null,
                error: err instanceof Error ? err.message : 'request failed',
            });
        }
    }, [tenantId]);

    useEffect(() => {
        const timer = window.setTimeout(() => {
            setReports([]);
            setSelectedReport(null);
            setWorkflowJobs([]);
            setSelectedWorkflowJob(null);
            setMcpStatus(null);
            setTlsStatus(null);
            setRateLimitStatus(null);
            setLangfuseStatus(null);
            setLangfuseReport(null);
            setLangfusePreview(null);
            setDualPlatform(null);
            setDualPlatformResult(null);
            setSelectedDualPlatforms([]);
            setVaultPolicy(null);
            setVaultReport(null);
            setVaultReports([]);
            setSelectedVaultReport(null);
            setDockerRuntime(null);
            setRequestProbe(null);
            setMessage(null);
        }, 0);
        return () => window.clearTimeout(timer);
    }, [tenantId]);

    useEffect(() => {
        const timer = window.setTimeout(() => {
            void loadAll();
            void probeRequestId();
        }, 0);
        return () => window.clearTimeout(timer);
    }, [loadAll, probeRequestId]);

    const runReport = async () => {
        const result = await runGovernanceReport(selectedCommand, {
            collection: collection.trim() || undefined,
            probe,
            no_db: noDb,
        });
        if (!result) return;
        const stored: GovernanceStoredReport = {
            report_id: result.report_id,
            tenant_id: result.tenant_id,
            subject_id: result.subject_id,
            outcome: result.report.status,
            report: result.report,
            action_version: result.action_version,
        };
        setReports((previous) => [stored, ...previous.filter((item) => item.report_id !== result.report_id)]);
        setSelectedReport(stored);
        setMessage({ type: 'success', text: `Governance report ${result.report_id} persisted: ${result.report.status}` });
    };

    const reloadReport = async (reportId: string | undefined) => {
        if (!reportId) return;
        const result = await reloadGovernanceReport(reportId);
        if (!result) return;
        setSelectedReport(result);
        setMessage({ type: 'success', text: `Reloaded ${reportId}` });
    };

    const updateSetting = (key: string, value: string | boolean) => {
        const item = config[key];
        setPendingSettings((previous) => ({ ...previous, [key]: parseConfigInput(item, value) }));
        setMessage(null);
    };

    const saveSettings = async () => {
        const entries = Object.entries(pendingSettings).filter(([key]) => config[key]?.mutable !== false);
        if (entries.length === 0) return;
        const ok = await updateConfig(Object.fromEntries(entries));
        if (!ok) {
            setMessage({ type: 'error', text: 'Failed to save exposed runtime settings' });
            return;
        }
        setPendingSettings({});
        setMessage({ type: 'success', text: 'Runtime settings saved through /api/config' });
        const configData = await getConfig();
        if (configData) setConfig(configData.config);
    };

    const workerControl = async (action: 'drain' | 'resume') => {
        const result = await setWorkerDrain(action, workerRole);
        if (!result) return;
        setWorkers(result);
        setMessage({ type: 'success', text: `Worker runtime ${action} request completed` });
    };



    const submitWorkflow = async () => {
        let parsedPayload: Record<string, unknown>;
        try {
            parsedPayload = asRecord(JSON.parse(workflowPayload));
        } catch (err) {
            setMessage({ type: 'error', text: err instanceof Error ? err.message : 'Workflow payload must be JSON' });
            return;
        }
        const jobId = `dashboard:${Date.now()}`;
        const steps = workflowSteps.split(',').map((step) => step.trim()).filter(Boolean);
        const job = await submitWorkflowJob({
            workflow_name: workflowName.trim() || 'cold_path',
            steps: steps.length > 0 ? steps : ['execute'],
            payload: parsedPayload,
            metadata: { submitted_from: 'operations_dashboard' },
            job_id: jobId,
            idempotency_key: jobId,
        });
        if (!job) return;
        setSelectedWorkflowJob(job);
        setWorkflowJobs((previous) => [job, ...previous.filter((item) => item.job_id !== job.job_id)]);
        setMessage({ type: 'success', text: `Workflow job ${job.job_id} submitted: ${job.status}` });
    };

    const reloadWorkflow = async (jobId: string | undefined) => {
        if (!jobId) return;
        const job = await getWorkflowJob(jobId);
        if (!job) return;
        setSelectedWorkflowJob(job);
        setWorkflowJobs((previous) => [job, ...previous.filter((item) => item.job_id !== job.job_id)]);
        setMessage({ type: 'success', text: `Workflow job ${job.job_id} reloaded: ${job.status}` });
    };

    const workflowDecision = async (action: 'cancel' | 'retry') => {
        if (!selectedWorkflowJob?.job_id) return;
        const job = await decideWorkflowJob(selectedWorkflowJob.job_id, action, workflowReason);
        if (!job) return;
        setSelectedWorkflowJob(job);
        setWorkflowJobs((previous) => [job, ...previous.filter((item) => item.job_id !== job.job_id)]);
        setMessage({ type: 'success', text: `Workflow job ${job.job_id} ${action}: ${job.status}` });
    };

    const runRedactionPreview = async () => {
        setRedactionError(null);
        let payload: unknown;
        try {
            payload = JSON.parse(redactionInput);
        } catch (err) {
            setRedactionError(err instanceof Error ? err.message : 'Invalid JSON payload');
            return;
        }
        const result = await previewRedaction(payload);
        if (!result) return;
        setRedactionResult(result);
        setMessage({ type: 'success', text: 'Redaction preview returned server policy output' });
    };

    const refreshOptionalStatuses = async () => {
        const [nextMcpStatus, nextTlsStatus, nextRateLimitStatus, nextLangfuseStatus, nextDualPlatform] = await Promise.all([
            getOptionalOperationalStatus('/v1/mcp/status'),
            getOptionalOperationalStatus('/v1/security/tls/status'),
            getOptionalOperationalStatus('/v1/admin/rate-limit/status'),
            getOptionalOperationalStatus('/v1/observability/langfuse/status'),
            getDualPlatformPlatforms(),
        ]);
        setMcpStatus(nextMcpStatus);
        setTlsStatus(nextTlsStatus);
        setRateLimitStatus(nextRateLimitStatus);
        setLangfuseStatus(nextLangfuseStatus);
        if (nextDualPlatform) {
            setDualPlatform(nextDualPlatform);
            setSelectedDualPlatforms((current) => {
                const available = nextDualPlatform.platforms ?? [];
                const retained = current.filter((platform) => available.includes(platform));
                return retained.length > 0 ? retained : available.slice(0, 1);
            });
        }
    };

    const loadLangfuseReport = async () => {
        const result = await getLangfuseReport(20);
        if (!result) return;
        setLangfuseReport(result);
        setMessage({ type: 'success', text: 'Langfuse report loaded without external export' });
    };

    const runLangfusePreview = async () => {
        setLangfuseError(null);
        let payload: unknown;
        try {
            payload = JSON.parse(langfusePayload);
        } catch (err) {
            setLangfuseError(err instanceof Error ? err.message : 'Invalid Langfuse payload JSON');
            return;
        }
        const result = await previewLangfuseExport({
            payload_type: 'trace',
            payload: asRecord(payload),
        });
        if (!result) return;
        setLangfusePreview(result);
        setMessage({ type: 'success', text: `Langfuse export preview hashed ${result.payload_hash}` });
    };

    const toggleDualPlatform = (platform: string, checked: boolean) => {
        setSelectedDualPlatforms((current) => {
            if (checked) return Array.from(new Set([...current, platform]));
            return current.filter((item) => item !== platform);
        });
        setMessage(null);
    };

    const submitDualPlatform = async () => {
        const available = dualPlatform?.platforms ?? [];
        const platforms = selectedDualPlatforms.filter((platform) => available.includes(platform));
        const objective = dualPlatformObjective.trim();
        if (!dualPlatform?.enabled || available.length === 0) {
            setMessage({ type: 'error', text: 'No dual-platform handler is available for this tenant' });
            return;
        }
        if (platforms.length === 0) {
            setMessage({ type: 'error', text: 'Select at least one dual-platform target' });
            return;
        }
        if (!objective) {
            setMessage({ type: 'error', text: 'Dual-platform objective is required' });
            return;
        }
        const submittedAt = Date.now();
        const result = await runDualPlatform({
            tasks: platforms.map((platform, index) => ({
                task_id: `dashboard:${submittedAt}:${platform}:${index}`,
                platform,
                objective,
                payload: { source: 'operations_dashboard' },
                metadata: { submitted_from: 'operations_dashboard', selected_platform_count: platforms.length },
            })),
            metadata: { submitted_from: 'operations_dashboard', selected_platforms: platforms },
        });
        if (!result) return;
        setDualPlatformResult(result);
        const rows = platformRows(result);
        if (hasPlatformFailure(result, rows)) {
            setMessage({ type: 'error', text: 'Dual-platform run returned platform failures; inspect per-platform status' });
            return;
        }
        setMessage({ type: 'success', text: `Dual-platform run returned ${platforms.length} platform result${platforms.length === 1 ? '' : 's'}` });
    };

    const runVaultReport = async () => {
        const requiredFrontmatter = vaultRequiredFrontmatter.split(',').map((item) => item.trim()).filter(Boolean);
        const forbiddenTags = vaultForbiddenTags.split(',').map((item) => item.trim()).filter(Boolean);
        const result = await runVaultGovernanceReport({
            source: vaultSource,
            collection: collection.trim() || 'general',
            materialize: vaultMaterialize,
            rules: {
                check_links: true,
                check_frontmatter: true,
                check_tags: true,
                required_frontmatter: requiredFrontmatter.length > 0 ? requiredFrontmatter : null,
                forbidden_tags: forbiddenTags,
            },
        });
        if (!result) return;
        setVaultReport(result);
        if (result.report_id) {
            const stored: VaultGovernanceStoredReport = {
                report_id: result.report_id,
                tenant_id: result.tenant_id,
                subject_id: result.subject_id,
                outcome: result.report?.status as string | undefined,
                source: result.source,
                persisted: result.persisted,
                action_version: result.action_version,
                report: result.report,
                request: { source: result.source, collection },
            };
            setVaultReports((previous) => [stored, ...previous.filter((item) => item.report_id !== stored.report_id)]);
            setSelectedVaultReport(stored);
        }
        setMessage({ type: 'success', text: `Vault governance report returned ${scalarText(result.report?.status ?? result.status)}` });
    };

    const reloadVaultReport = async (reportId: string | undefined) => {
        if (!reportId) return;
        const result = await reloadVaultGovernanceReport(reportId);
        if (!result) return;
        setSelectedVaultReport(result);
        setVaultReports((previous) => [result, ...previous.filter((item) => item.report_id !== result.report_id)]);
        setMessage({ type: 'success', text: `Reloaded vault governance report ${result.report_id}` });
    };

    const dockerControl = async (action: 'drain' | 'resume') => {
        const result = await setDockerRuntimeDrain(action, dockerRole);
        if (!result) return;
        setDockerRuntime(result);
        setMessage({ type: 'success', text: `Docker runtime ${action} request completed` });
    };


    return (
        <div className="animate-fadeIn operations-page">
            <div className="page-header">
                <h2>Operations & Governance</h2>
                <p>Observed runtime contracts, persisted governance reports, provider routing, MCP configuration, and operational gaps.</p>
            </div>

            {(error || message) && (
                <div className={`config-alert ${error || message?.type === 'error' ? 'config-alert-error' : 'config-alert-success'}`}>
                    {error || message?.text}
                </div>
            )}

            <div className="ops-grid">
                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Governance reports</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void loadAll()} disabled={loading}>Refresh</button>
                    </div>
                    <div className="ops-form-grid">
                        <label>
                            <span className="form-label">Command</span>
                            <select className="form-select" value={selectedCommand} onChange={(event) => setSelectedCommand(event.target.value)}>
                                {(availableCommands.length ? availableCommands : ['doctor', 'lint', 'graph-check', 'provenance-check']).map((command) => (
                                    <option key={command} value={command}>{GOVERNANCE_COMMAND_LABELS[command] ?? command}</option>
                                ))}
                            </select>
                        </label>
                        <label>
                            <span className="form-label">Collection</span>
                            <input className="form-input" value={collection} onChange={(event) => setCollection(event.target.value)} />
                        </label>
                        <label className="ops-checkbox">
                            <input type="checkbox" checked={probe} onChange={(event) => setProbe(event.target.checked)} />
                            Probe dependencies
                        </label>
                        <label className="ops-checkbox">
                            <input type="checkbox" checked={noDb} onChange={(event) => setNoDb(event.target.checked)} />
                            Doctor no-db
                        </label>
                    </div>
                    <button type="button" className="btn btn-primary" onClick={() => void runReport()} disabled={loading || !selectedCommand}>
                        Run persisted report
                    </button>
                    {commands && (
                        <p className="ops-muted">Contract {commands.action_version}; read-only checks {commands.read_only_checks ? 'enabled' : 'not reported'}; shell subprocess {commands.shell_subprocess_invoked ? 'reported' : 'not invoked by API'}.</p>
                    )}
                    <div className="ops-report-list">
                        {reports.length === 0 ? <p className="ops-muted">No persisted governance report returned by this tenant.</p> : reports.slice(0, 8).map((report) => {
                            const status = reportStatus(report);
                            return (
                                <button key={report.report_id ?? `${report.created_at}-${status}`} type="button" className="ops-report-row" onClick={() => setSelectedReport(report)}>
                                    <span>{report.report_id ?? 'report without id'}</span>
                                    <span className={`badge ${badgeClass(status)}`}>{status}</span>
                                </button>
                            );
                        })}
                    </div>
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Selected report evidence</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void reloadReport(selectedReport?.report_id)} disabled={!selectedReport?.report_id || loading}>Reload</button>
                    </div>
                    {selectedReportBody ? (
                        <>
                            <div className="ops-status-line">
                                <span>{selectedReportBody.command}</span>
                                <span className={`badge ${badgeClass(selectedReportBody.status)}`}>{selectedReportBody.status}</span>
                            </div>
                            {selectedReportBody.summary && renderDetails(selectedReportBody.summary, ['message', 'finding_count', 'error_count', 'warning_count', 'passed'])}
                            <h4>Findings</h4>
                            {(selectedReportBody.findings ?? []).length === 0 ? <p className="ops-muted">No findings in this report payload.</p> : (
                                <ul className="ops-list">
                                    {(selectedReportBody.findings ?? []).slice(0, 6).map((finding, index) => (
                                        <li key={index}>
                                            <span className={`badge ${badgeClass(finding.severity)}`}>{finding.severity ?? 'finding'}</span>
                                            <span>{finding.message ?? finding.code ?? JSON.stringify(finding)}</span>
                                        </li>
                                    ))}
                                </ul>
                            )}
                            <h4>Dependencies</h4>
                            {(selectedReportBody.dependencies ?? []).length === 0 ? <p className="ops-muted">No dependency payload in this report.</p> : (
                                <ul className="ops-list">
                                    {(selectedReportBody.dependencies ?? []).map((dependency, index) => (
                                        <li key={index}>{scalarText(dependency.name)} · {scalarText(dependency.available)} · {scalarText(dependency.read_only)}</li>
                                    ))}
                                </ul>
                            )}
                        </>
                    ) : (
                        <p className="ops-muted">Select or run a report to inspect persisted evidence.</p>
                    )}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Provider output and routing</h3>
                    </div>
                    <div className="ops-table-wrap">
                        <table className="ops-table">
                            <thead><tr><th>Kind</th><th>Selected</th><th>Status</th><th>Readiness</th><th>Model</th></tr></thead>
                            <tbody>
                                {providerRows.map((row) => (
                                    <tr key={row.kind}>
                                        <td>{row.kind}</td>
                                        <td>{row.selected}</td>
                                        <td><span className={`badge ${badgeClass(row.status)}`}>{row.status}</span></td>
                                        <td>{row.readiness}</td>
                                        <td><code>{row.model}</code></td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                    <div className="ops-settings-grid">
                        {['rag_llm_cost_routing_enabled', 'rag_llm_cheap_model', 'rag_llm_expensive_model', 'rag_llm_cost_route_overrides', 'rag_budget_llm_max_output_tokens', 'rag_answer_streaming_enabled'].map((key) => {
                            const item = config[key];
                            const value = key in pendingSettings ? pendingSettings[key] : editableValue(item);
                            return (
                                <label key={key}>
                                    <span className="form-label">{key}</span>
                                    {item?.type === 'boolean' ? (
                                        <input type="checkbox" checked={Boolean(value)} onChange={(event) => updateSetting(key, event.target.checked)} disabled={!item || item.mutable === false} />
                                    ) : (
                                        <input className="form-input" value={String(value)} onChange={(event) => updateSetting(key, event.target.value)} disabled={!item || item.mutable === false} />
                                    )}
                                    {!item && <small>Not exposed by /api/config.</small>}
                                    {item?.mutable === false && <small>Read-only in runtime config.</small>}
                                </label>
                            );
                        })}
                    </div>
                    <button type="button" className="btn btn-primary" onClick={() => void saveSettings()} disabled={Object.keys(pendingSettings).length === 0 || loading}>Save exposed routing settings</button>
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">MCP and access controls</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void refreshOptionalStatuses()} disabled={loading}>Refresh statuses</button>
                    </div>
                    {renderDetails({
                        rag_mcp_enabled: optionalText(config, 'rag_mcp_enabled'),
                        rag_mcp_transport: optionalText(config, 'rag_mcp_transport'),
                        rag_mcp_http_enabled: optionalText(config, 'rag_mcp_http_enabled'),
                        rag_mcp_http_path: optionalText(config, 'rag_mcp_http_path'),
                        rag_mcp_timeout_ms: optionalText(config, 'rag_mcp_timeout_ms'),
                        rag_mcp_max_response_bytes: optionalText(config, 'rag_mcp_max_response_bytes'),
                    }, ['rag_mcp_enabled', 'rag_mcp_transport', 'rag_mcp_http_enabled', 'rag_mcp_http_path', 'rag_mcp_timeout_ms', 'rag_mcp_max_response_bytes'])}
                    <h4>MCP status endpoint</h4>
                    {renderDetails(statusPayload(mcpStatus), ['endpoint', 'mounted', 'status', 'request_id', 'enabled', 'transport', 'path', 'read_only', 'error'])}
                    {!mcpStatus?.mounted && <p className="ops-muted">No /v1/mcp/status endpoint is mounted yet; adapter health remains available through the MCP read-only tool contract.</p>}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Security, rate limits, and request IDs</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void probeRequestId()}>Probe Request ID</button>
                    </div>
                    {renderDetails({
                        request_probe_status: requestProbe?.status ?? 'not probed',
                        x_request_id: requestProbe?.requestId ?? 'not observed',
                        current_ui_protocol: window.location.protocol.replace(':', ''),
                        api_version: apiInfo?.api_version,
                        rag_enabled: apiInfo?.rag_enabled,
                        rag_budget_enforcer_enabled: optionalText(config, 'rag_budget_enforcer_enabled'),
                        rag_runtime_provider_timeout_ms: optionalText(config, 'rag_runtime_provider_timeout_ms'),
                        rag_runtime_max_latency_ms: optionalText(config, 'rag_runtime_max_latency_ms'),
                        rag_runtime_audit_trail_enabled: optionalText(config, 'rag_runtime_audit_trail_enabled'),
                        rag_vault_governance_enabled: optionalText(config, 'rag_vault_governance_enabled'),
                    }, ['request_probe_status', 'x_request_id', 'current_ui_protocol', 'api_version', 'rag_enabled', 'rag_budget_enforcer_enabled', 'rag_runtime_provider_timeout_ms', 'rag_runtime_max_latency_ms', 'rag_runtime_audit_trail_enabled', 'rag_vault_governance_enabled'])}
                    {requestProbe?.error && <p className="ops-error">{requestProbe.error}</p>}
                    <h4>TLS status endpoint</h4>
                    {renderDetails(statusPayload(tlsStatus), ['endpoint', 'mounted', 'status', 'request_id', 'https_enabled', 'cert_present', 'cert_source', 'error'])}
                    <h4>Rate-limit status endpoint</h4>
                    {renderDetails(statusPayload(rateLimitStatus), ['endpoint', 'mounted', 'status', 'request_id', 'enabled', 'limit', 'remaining', 'reset_at', 'bucket', 'error'])}
                    {(!tlsStatus?.mounted || !rateLimitStatus?.mounted) && <p className="ops-muted">TLS certificate status and global rate-limit counters require dedicated dashboard status endpoints before this UI can mark them healthy.</p>}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Vault governance</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void getVaultGovernancePolicy().then((result) => result && setVaultPolicy(result))} disabled={loading}>Reload policy</button>
                    </div>
                    {renderDetails({
                        enabled: vaultPolicy?.enabled ?? 'not loaded',
                        tenant_id: vaultPolicy?.tenant_id,
                        policy_rules: Object.keys(asRecord(vaultPolicy?.policy)).join(', ') || 'not loaded',
                        rag_vault_governance_enabled: optionalText(config, 'rag_vault_governance_enabled'),
                    }, ['enabled', 'tenant_id', 'policy_rules', 'rag_vault_governance_enabled'])}
                    <div className="ops-form-grid">
                        <label>
                            <span className="form-label">Source</span>
                            <select className="form-select" value={vaultSource} onChange={(event) => setVaultSource(event.target.value as 'configured_vault' | 'snapshot_export')}>
                                <option value="configured_vault">configured_vault</option>
                                <option value="snapshot_export">snapshot_export</option>
                            </select>
                        </label>
                        <label>
                            <span className="form-label">Required frontmatter</span>
                            <input className="form-input" value={vaultRequiredFrontmatter} onChange={(event) => setVaultRequiredFrontmatter(event.target.value)} placeholder="tenant_id, source" />
                        </label>
                        <label>
                            <span className="form-label">Forbidden tags</span>
                            <input className="form-input" value={vaultForbiddenTags} onChange={(event) => setVaultForbiddenTags(event.target.value)} placeholder="needs-review" />
                        </label>
                        <label className="ops-checkbox">
                            <input type="checkbox" checked={vaultMaterialize} onChange={(event) => setVaultMaterialize(event.target.checked)} />
                            Materialize AGENT_SCHEMA.md
                        </label>
                    </div>
                    <div className="ops-form-grid">
                        <button type="button" className="btn btn-primary" onClick={() => void runVaultReport()} disabled={loading}>Run vault governance report</button>
                        <button type="button" className="btn btn-secondary" onClick={() => void listVaultGovernanceReports().then((result) => { if (result) { setVaultReports(result); setSelectedVaultReport(result[0] ?? null); } })} disabled={loading}>Reload vault reports</button>
                        <button type="button" className="btn btn-secondary" onClick={() => void reloadVaultReport(selectedVaultReport?.report_id)} disabled={loading || !selectedVaultReport?.report_id}>Reload selected vault report</button>
                    </div>
                    {vaultReport && (
                        <div className="ops-redaction-result">
                            <h4>Vault governance response</h4>
                            {renderDetails({
                                enabled: vaultReport.enabled,
                                source: vaultReport.source,
                                status: vaultReport.report?.status ?? vaultReport.status,
                                persisted: vaultReport.persisted ?? false,
                                report_id: vaultReport.report_id,
                                materialized: vaultReport.materialized ? 'yes' : 'no',
                                tenant_id: vaultReport.tenant_id,
                            }, ['enabled', 'source', 'status', 'persisted', 'report_id', 'materialized', 'tenant_id'])}
                            <pre>{JSON.stringify(vaultReport.report, null, 2)}</pre>
                        </div>
                    )}
                    <div className="ops-report-list" aria-label="Vault governance reports">
                        {vaultReports.length === 0 ? <p className="ops-muted">No persisted vault governance report returned by this tenant.</p> : vaultReports.slice(0, 8).map((report) => (
                            <button key={report.report_id} type="button" className="ops-report-row" onClick={() => setSelectedVaultReport(report)}>
                                <span>{report.report_id}</span>
                                <span className={`badge ${badgeClass(report.outcome ?? asRecord(report.report).status)}`}>{scalarText(report.outcome ?? asRecord(report.report).status)}</span>
                            </button>
                        ))}
                    </div>
                    {selectedVaultReport && (
                        <div className="ops-redaction-result">
                            <h4>Selected vault report evidence</h4>
                            {renderDetails(selectedVaultReport, ['report_id', 'tenant_id', 'subject_id', 'outcome', 'source', 'persisted', 'action_version', 'created_at'])}
                            <pre>{JSON.stringify(selectedVaultReport.report ?? selectedVaultReport, null, 2)}</pre>
                        </div>
                    )}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Docker runtime</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void getDockerRuntimeStatus().then((result) => result && setDockerRuntime(result))} disabled={loading}>Reload Docker</button>
                    </div>
                    {renderDetails({
                        api_version: dockerRuntime?.api_version,
                        managed: dockerRuntime?.managed ?? 'not loaded',
                        allowed_operations: dockerRuntime?.allowed_operations?.join(', ') || 'not loaded',
                        managed_roles: dockerRuntime?.managed_roles?.join(', ') || 'not loaded',
                        status: asRecord(dockerRuntime?.docker_runtime).status,
                        docker_available: asRecord(dockerRuntime?.docker_runtime).docker_available,
                        worker_count: asRecord(dockerRuntime?.docker_runtime).worker_count,
                        healthy_count: asRecord(dockerRuntime?.docker_runtime).healthy_count,
                    }, ['api_version', 'managed', 'allowed_operations', 'managed_roles', 'status', 'docker_available', 'worker_count', 'healthy_count'])}
                    <div className="ops-form-grid">
                        <label>
                            <span className="form-label">Managed role (optional)</span>
                            <input className="form-input" value={dockerRole} onChange={(event) => setDockerRole(event.target.value)} placeholder="ingestion, retrieval, graph..." />
                        </label>
                        <button type="button" className="btn btn-secondary" onClick={() => void dockerControl('drain')} disabled={loading}>Drain Docker runtime</button>
                        <button type="button" className="btn btn-primary" onClick={() => void dockerControl('resume')} disabled={loading}>Resume Docker runtime</button>
                    </div>
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Langfuse observability</h3>
                    </div>
                    {renderDetails({
                        api_status: langfuseStatus?.status ?? 'not checked',
                        api_mounted: langfuseStatus?.mounted ?? false,
                        api_request_id: langfuseStatus?.request_id ?? 'not observed',
                        api_readiness: asRecord(langfuseStatus?.payload).readiness,
                        api_langfuse: asRecord(langfuseStatus?.payload).langfuse,
                        selected_provider: providerConfig?.providers?.observability?.selected,
                        option_status: observabilityOption?.status,
                        readiness: observabilityReadiness.status,
                        ready: observabilityReadiness.ready,
                        endpoint_url: observabilityConfig.endpoint_url,
                        api_key: observabilityConfig.api_key,
                        rag_observability_provider: optionalText(config, 'rag_observability_provider'),
                        export_enabled: optionalText(config, 'rag_retrieval_observability_export_enabled'),
                        export_sinks: optionalText(config, 'rag_retrieval_observability_export_sinks'),
                        service_name: optionalText(config, 'rag_retrieval_observability_export_service_name'),
                        environment: optionalText(config, 'rag_retrieval_observability_export_environment'),
                        langfuse_timeout: optionalText(config, 'langfuse_timeout'),
                    }, ['api_status', 'api_mounted', 'api_request_id', 'api_readiness', 'api_langfuse', 'selected_provider', 'option_status', 'readiness', 'ready', 'endpoint_url', 'api_key', 'rag_observability_provider', 'export_enabled', 'export_sinks', 'service_name', 'environment', 'langfuse_timeout'])}
                    <div className="ops-form-grid">
                        <button type="button" className="btn btn-secondary" onClick={() => void loadLangfuseReport()} disabled={loading}>Load Langfuse report</button>
                        <button type="button" className="btn btn-primary" onClick={() => void runLangfusePreview()} disabled={loading}>Preview Langfuse export</button>
                    </div>
                    <label>
                        <span className="form-label">Langfuse preview payload JSON</span>
                        <textarea className="form-input ops-textarea" rows={4} value={langfusePayload} onChange={(event) => setLangfusePayload(event.target.value)} />
                    </label>
                    {langfuseError && <div className="error-message">{langfuseError}</div>}
                    {langfuseReport && (
                        <div className="ops-redaction-result">
                            <h4>Langfuse report</h4>
                            <pre>{JSON.stringify({ report: langfuseReport.report, network_checked: langfuseReport.network_checked, external_export_attempted: langfuseReport.external_export_attempted }, null, 2)}</pre>
                        </div>
                    )}
                    {langfusePreview && (
                        <div className="ops-redaction-result">
                            <h4>Langfuse export preview</h4>
                            <pre>{JSON.stringify({ payload_hash: langfusePreview.payload_hash, would_export: langfusePreview.would_export, network_checked: langfusePreview.network_checked, external_export_attempted: langfusePreview.external_export_attempted, redacted_payload: langfusePreview.redacted_payload }, null, 2)}</pre>
                        </div>
                    )}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Dual-platform execution</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void getDualPlatformPlatforms().then((result) => { if (result) { setDualPlatform(result); setSelectedDualPlatforms((current) => { const retained = current.filter((platform) => result.platforms.includes(platform)); return retained.length > 0 ? retained : result.platforms.slice(0, 1); }); } })} disabled={loading}>Refresh platforms</button>
                    </div>
                    {renderDetails({
                        enabled: dualPlatform?.enabled ?? 'not loaded',
                        tenant_id: dualPlatform?.tenant_id,
                        subject_id: dualPlatform?.subject_id,
                        platforms: dualPlatform?.platforms?.join(', ') || 'none reported',
                    }, ['enabled', 'tenant_id', 'subject_id', 'platforms'])}
                    <label>
                        <span className="form-label">Objective</span>
                        <textarea className="form-input ops-textarea" rows={3} value={dualPlatformObjective} onChange={(event) => { setDualPlatformObjective(event.target.value); setMessage(null); }} />
                    </label>
                    <fieldset className="ops-platform-selector">
                        <legend className="form-label">Registered platforms</legend>
                        {(dualPlatform?.platforms ?? []).length === 0 ? <p className="ops-muted">No registered platform reported.</p> : (dualPlatform?.platforms ?? []).map((platform) => (
                            <label key={platform} className="ops-checkbox">
                                <input
                                    type="checkbox"
                                    checked={selectedDualPlatforms.includes(platform)}
                                    onChange={(event) => toggleDualPlatform(platform, event.target.checked)}
                                />
                                {platform}
                            </label>
                        ))}
                    </fieldset>
                    <button type="button" className="btn btn-primary" onClick={() => void submitDualPlatform()} disabled={loading || !(dualPlatform?.enabled && dualPlatform.platforms.length > 0)}>Run selected platforms</button>
                    {dualPlatformResult && (
                        <div className="ops-redaction-result">
                            <h4>Dual-platform result</h4>
                            {platformRows(dualPlatformResult).length > 0 && (
                                <div className="ops-table-wrap">
                                    <table className="ops-table">
                                        <thead><tr><th>Platform</th><th>Task ID</th><th>Status</th><th>Error</th></tr></thead>
                                        <tbody>
                                            {platformRows(dualPlatformResult).map((row) => (
                                                <tr key={`${row.platform}-${row.taskId}`}>
                                                    <td>{row.platform}</td>
                                                    <td><code>{row.taskId}</code></td>
                                                    <td><span className={`badge ${badgeClass(row.status)}`}>{row.status}</span></td>
                                                    <td>{row.error}</td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            )}
                            <pre>{JSON.stringify(dualPlatformResult.result, null, 2)}</pre>
                        </div>
                    )}
                </section>





                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Durable workflow controls</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void getWorkflowStatus(true).then((result) => result && setWorkflowStatus(result.status))} disabled={loading}>Verify status</button>
                    </div>
                    {workflowStatus ? renderDetails(workflowStatus, ['provider', 'durable_store_configured', 'temporal_configured', 'temporal_sdk_available', 'verified_connection', 'verified_isolation', 'job_count', 'verification_error_type']) : <p className="ops-muted">Workflow status was not returned by /v1/workflows/status.</p>}
                    <div className="ops-form-grid">
                        <label>
                            <span className="form-label">Workflow name</span>
                            <input className="form-input" value={workflowName} onChange={(event) => setWorkflowName(event.target.value)} />
                        </label>
                        <label>
                            <span className="form-label">Steps</span>
                            <input className="form-input" value={workflowSteps} onChange={(event) => setWorkflowSteps(event.target.value)} placeholder="execute,archive_validate" />
                        </label>
                    </div>
                    <label>
                        <span className="form-label">Payload JSON</span>
                        <textarea className="form-input ops-textarea" rows={4} value={workflowPayload} onChange={(event) => setWorkflowPayload(event.target.value)} />
                    </label>
                    <button type="button" className="btn btn-primary" onClick={() => void submitWorkflow()} disabled={loading}>Submit workflow job</button>
                    <div className="ops-report-list">
                        {workflowJobs.length === 0 ? <p className="ops-muted">No workflow jobs returned by this tenant.</p> : workflowJobs.slice(0, 8).map((job) => (
                            <button key={job.job_id} type="button" className="ops-report-row" onClick={() => setSelectedWorkflowJob(job)}>
                                <span>{job.job_id}</span>
                                <span>{job.workflow_name}</span>
                                <span className={`badge ${badgeClass(job.status)}`}>{job.status}</span>
                            </button>
                        ))}
                    </div>
                    {selectedWorkflowJob && (
                        <div className="ops-redaction-result">
                            <div className="ops-status-line">
                                <strong>{selectedWorkflowJob.job_id}</strong>
                                <span className={`badge ${badgeClass(selectedWorkflowJob.status)}`}>{selectedWorkflowJob.status}</span>
                            </div>
                            {renderDetails(selectedWorkflowJob as Record<string, unknown>, ['workflow_name', 'active_step', 'completed_steps', 'checkpoint_version', 'terminal', 'error'])}
                            <div className="ops-form-grid">
                                <label>
                                    <span className="form-label">Decision reason</span>
                                    <input className="form-input" value={workflowReason} onChange={(event) => setWorkflowReason(event.target.value)} />
                                </label>
                                <button type="button" className="btn btn-secondary" onClick={() => void reloadWorkflow(selectedWorkflowJob.job_id)} disabled={loading}>Reload workflow</button>
                                <button type="button" className="btn btn-secondary" onClick={() => void workflowDecision('retry')} disabled={loading}>Retry workflow</button>
                                <button type="button" className="btn btn-danger" onClick={() => void workflowDecision('cancel')} disabled={loading}>Cancel workflow</button>
                            </div>
                        </div>
                    )}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Governance redaction preview</h3>
                    </div>
                    <p className="ops-muted">Preview the server-side redaction policy used by governance artifacts. The request sends only the JSON payload entered here.</p>
                    <label>
                        <span className="form-label">Preview payload JSON</span>
                        <textarea
                            className="form-input ops-textarea"
                            value={redactionInput}
                            onChange={(event) => setRedactionInput(event.target.value)}
                            rows={7}
                        />
                    </label>
                    <button type="button" className="btn btn-primary" onClick={() => void runRedactionPreview()} disabled={loading}>Preview redaction</button>
                    {redactionError && <p className="ops-error">{redactionError}</p>}
                    {redactionResult && (
                        <div className="ops-redaction-result">
                            <h4>Redacted output</h4>
                            <pre>{JSON.stringify(redactionResult.redacted, null, 2)}</pre>
                            <h4>Policy</h4>
                            <pre>{JSON.stringify(redactionResult.policy, null, 2)}</pre>
                        </div>
                    )}
                </section>

                <section className="card ops-card">
                    <div className="card-header">
                        <h3 className="card-title">Worker runtime</h3>
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void getWorkers().then((result) => result && setWorkers(result))} disabled={loading}>Refresh</button>
                    </div>
                    {renderDetails({
                        status: workerRuntime.status,
                        runtime: workerMetadata.runtime,
                        docker_available: workerMetadata.docker_available,
                        worker_count: workerMetadata.worker_count,
                        healthy_count: workerMetadata.healthy_count,
                        accepting_count: workerMetadata.accepting_count,
                        last_checked_at: workerMetadata.last_checked_at,
                    }, ['status', 'runtime', 'docker_available', 'worker_count', 'healthy_count', 'accepting_count', 'last_checked_at'])}
                    <div className="ops-form-grid">
                        <label>
                            <span className="form-label">Worker role (optional)</span>
                            <input className="form-input" value={workerRole} onChange={(event) => setWorkerRole(event.target.value)} placeholder="ingestion, retrieval, graph..." />
                        </label>
                        <button type="button" className="btn btn-secondary" onClick={() => void workerControl('drain')} disabled={loading}>Drain</button>
                        <button type="button" className="btn btn-primary" onClick={() => void workerControl('resume')} disabled={loading}>Resume</button>
                    </div>
                </section>
            </div>

            <section className="card ops-card">
                <div className="card-header">
                    <h3 className="card-title">Exposed operational config keys</h3>
                </div>
                <div className="ops-key-grid">
                    {WATCHED_CONFIG_KEYS.map((key) => (
                        <div key={key} className="ops-key-card">
                            <strong>{key}</strong>
                            <span>{optionalText(config, key)}</span>
                        </div>
                    ))}
                </div>
            </section>
        </div>
    );
}
