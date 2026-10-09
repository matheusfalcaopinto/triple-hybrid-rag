import { FormEvent, useEffect, useMemo, useState } from 'react';
import { History, Loader2, Rocket, Save, Sliders } from 'lucide-react';
import { useParams } from 'react-router-dom';
import {
  useAgent,
  useAgentVersions,
  useCreateAgentVersion,
  usePublishAgentVersion,
  useRollbackAgentVersion,
} from '../../api/hooks/useAgents';
import { useAuth } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';
import { Textarea } from '../../components/ui/textarea';
import type { AgentVersion, ModelConfig, ToolsConfig } from '../../api/types';

const defaultModelConfig: ModelConfig = {
  provider: 'openai',
  model: 'gpt-4.1-mini',
  temperature: 0.7,
  max_tokens: 1024,
};

const defaultToolsConfig: ToolsConfig = {
  email: { enabled: false, config: null },
  calendar: { enabled: false, config: null },
  whatsapp_messaging: { enabled: false, config: null },
  crm_lookup: { enabled: false, config: null },
  crm_write: { enabled: false, config: null },
  handoff: { enabled: false, config: null },
  whatsapp_calling: { enabled: false, config: null },
  runtime_tools: {
    allowlist: [],
    writes_enabled: false,
    schema_hashes: {},
  },
};

type DraftForm = {
  name: string;
  prompt: string;
  provider: string;
  model: string;
  temperature: string;
  maxTokens: string;
  toolsJson: string;
};

function copyToolsConfig(tools?: ToolsConfig): ToolsConfig {
  return {
    ...defaultToolsConfig,
    ...(tools ?? {}),
    runtime_tools: {
      ...defaultToolsConfig.runtime_tools,
      ...(tools?.runtime_tools ?? {}),
      schema_hashes: { ...(tools?.runtime_tools?.schema_hashes ?? {}) },
      allowlist:
        tools?.runtime_tools?.allowlist === null
          ? null
          : [...(tools?.runtime_tools?.allowlist ?? defaultToolsConfig.runtime_tools.allowlist ?? [])],
    },
  };
}

function versionToForm(version?: AgentVersion): DraftForm {
  const model = version?.llm_config ?? version?.model_config ?? defaultModelConfig;
  const tools = copyToolsConfig(version?.tools_config);
  return {
    name: version ? nextDraftName(version.name) : 'v1',
    prompt: version?.prompt ?? '',
    provider: model.provider,
    model: model.model,
    temperature: String(model.temperature),
    maxTokens: String(model.max_tokens),
    toolsJson: JSON.stringify(tools, null, 2),
  };
}

function nextDraftName(name: string): string {
  const match = name.match(/^(.*?)(\d+)$/);
  if (!match) return `${name}-draft`;
  return `${match[1]}${Number(match[2]) + 1}`;
}

function parseJsonRecord(value: string, label: string): Record<string, unknown> {
  const parsed = JSON.parse(value || '{}') as unknown;
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`${label} must be a JSON object.`);
  }
  return parsed as Record<string, unknown>;
}

function parseToolsConfig(form: DraftForm): ToolsConfig {
  const parsed = parseJsonRecord(form.toolsJson, 'Tools configuration') as Partial<ToolsConfig>;
  if (
    !Object.prototype.hasOwnProperty.call(parsed, 'runtime_tools') ||
    !parsed.runtime_tools ||
    typeof parsed.runtime_tools !== 'object' ||
    Array.isArray(parsed.runtime_tools)
  ) {
    throw new Error('Tools configuration must include a runtime_tools JSON object.');
  }
  return parsed as ToolsConfig;
}

function formatError(error: unknown): string {
  return error instanceof Error ? error.message : 'The control-plane API rejected the request.';
}

function runtimePolicyText(tools: ToolsConfig): string {
  const allowlist = tools.runtime_tools.allowlist;
  const allowlistText =
    allowlist === null
      ? 'default read allowlist'
      : allowlist.length === 0
        ? 'no runtime tools'
        : allowlist.join(', ');
  return `${allowlistText}; writes ${tools.runtime_tools.writes_enabled ? 'enabled' : 'disabled'}`;
}

const AgentConfig = () => {
  const { id = '' } = useParams();
  const { user, currentEstablishment } = useAuth();
  const { data: agent, isLoading, isError } = useAgent(id);
  const {
    data: versions = [],
    isLoading: versionsLoading,
    isError: versionsError,
  } = useAgentVersions(id);
  const createVersion = useCreateAgentVersion();
  const publishVersion = usePublishAgentVersion();
  const rollbackVersion = useRollbackAgentVersion();
  const activeVersion = versions.find((version) => version.id === agent?.active_version_id);
  const baseVersion = activeVersion ?? versions[0];
  const llmConfig = activeVersion?.llm_config ?? activeVersion?.model_config;
  const enabledTools = activeVersion
    ? Object.values(activeVersion.tools_config).filter((tool) => tool.enabled).length
    : 0;
  const canAdminAgent =
    !!user?.is_superuser ||
    (!!agent?.establishment_id &&
      currentEstablishment?.establishment_id === agent.establishment_id &&
      currentEstablishment.role === 'admin');
  const [form, setForm] = useState<DraftForm>(() => versionToForm());
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pending =
    createVersion.isPending || publishVersion.isPending || rollbackVersion.isPending;

  useEffect(() => {
    setForm(versionToForm(baseVersion));
    setMessage(null);
    setError(null);
  }, [id, baseVersion?.id]);

  const sortedVersions = useMemo(
    () =>
      [...versions].sort((left, right) => {
        const leftTime = Date.parse(left.created_at ?? left.published_at ?? '');
        const rightTime = Date.parse(right.created_at ?? right.published_at ?? '');
        return (Number.isNaN(rightTime) ? 0 : rightTime) - (Number.isNaN(leftTime) ? 0 : leftTime);
      }),
    [versions]
  );

  const handleCreateDraft = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!agent || pending) return;

    setError(null);
    setMessage(null);
    try {
      const model: ModelConfig = {
        provider: form.provider.trim() || defaultModelConfig.provider,
        model: form.model.trim() || defaultModelConfig.model,
        temperature: Number(form.temperature),
        max_tokens: Number(form.maxTokens),
      };
      if (!Number.isFinite(model.temperature) || model.temperature < 0 || model.temperature > 2) {
        throw new Error('Temperature must be between 0 and 2.');
      }
      if (!Number.isInteger(model.max_tokens) || model.max_tokens < 1) {
        throw new Error('Max tokens must be a positive whole number.');
      }
      const draft = await createVersion.mutateAsync({
        agentId: agent.id,
        data: {
          name: form.name.trim(),
          prompt: form.prompt.trim(),
          model,
          tools: parseToolsConfig(form),
        },
      });
      setMessage(`Draft ${draft.name} saved. Publish it when ready.`);
      setForm((current) => ({
        ...current,
        name: nextDraftName(draft.name),
      }));
    } catch (caught) {
      setError(formatError(caught));
    }
  };

  const handlePublish = async (version: AgentVersion) => {
    if (!agent || pending) return;

    setError(null);
    setMessage(null);
    try {
      const result = await publishVersion.mutateAsync({ agentId: agent.id, versionId: version.id });
      setMessage(`Published ${version.name}. Active version is ${result.active_version_id}.`);
    } catch (caught) {
      setError(formatError(caught));
    }
  };

  const handleRollback = async (version: AgentVersion) => {
    if (!agent || pending) return;

    setError(null);
    setMessage(null);
    try {
      const result = await rollbackVersion.mutateAsync({ agentId: agent.id, versionId: version.id });
      setMessage(`Rolled back to ${version.name}. Active version is ${result.active_version_id}.`);
    } catch (caught) {
      setError(formatError(caught));
    }
  };

  if (isLoading || versionsLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', justifyContent: 'center', padding: 40 }}>
          <Loader2 className="animate-spin" size={32} />
        </div>
      </div>
    );
  }

  if (isError || !agent) {
    return (
      <div className="section">
        <div className="card" style={{ color: 'var(--error)' }}>
          Unable to load this agent from the control-plane API.
        </div>
      </div>
    );
  }

  return (
    <div className="section">
      <div className="card">
        <div className="section-title">
          <h2>Agent configuration</h2>
          <span className="tag">{agent.is_active === false ? 'inactive' : 'active'}</span>
        </div>
        {versionsError && (
          <div className="card" style={{ color: 'var(--error)', marginBottom: 16, borderRadius: 12 }}>
            Unable to load this agent's version history from the control-plane API.
          </div>
        )}
        {agent.description && (
          <p style={{ color: 'var(--muted)', marginTop: 0 }}>{agent.description}</p>
        )}
        <div className="grid-2">
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>Prompt</h3>
            <p style={{ color: 'var(--muted)' }}>
              {activeVersion?.prompt || 'No active prompt version is configured.'}
            </p>
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>LLM parameters</h3>
            <div style={{ display: 'grid', gap: 8, fontSize: 13 }}>
              <span>Provider: {llmConfig?.provider || 'Not configured'}</span>
              <span>Model: {llmConfig?.model || 'Not configured'}</span>
              <span>Temperature: {llmConfig?.temperature ?? 'Not configured'}</span>
              <span>Version: {activeVersion?.name ?? 'No active version'}</span>
            </div>
          </div>
        </div>
        <div className="grid-2">
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>Call settings</h3>
            <ul style={{ listStyle: 'none', padding: 0, margin: 0, color: 'var(--muted)', fontSize: 13, display: 'grid', gap: 6 }}>
              <li>Status: {agent.is_active === false ? 'Inactive' : 'Active'}</li>
              <li>Active version id: {agent.active_version_id || 'Not configured'}</li>
              <li>Enabled tools: {enabledTools}</li>
            </ul>
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>Version routing</h3>
            <p style={{ color: 'var(--muted)' }}>
              {activeVersion
                ? `Published version ${activeVersion.name} is active for this agent.`
                : 'Publish a draft version before routing runtime traffic to this agent.'}
            </p>
            <span className="tag" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Sliders size={12} /> Runtime routing comes from published agent versions
            </span>
          </div>
        </div>
        {!canAdminAgent && (
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>Read-only access</h3>
            <p style={{ color: 'var(--muted)', margin: 0 }}>
              Operators and viewers can inspect published configuration. Draft creation,
              publication and rollback require an administrator for this agent tenant.
            </p>
          </div>
        )}
      </div>

      {canAdminAgent && (
        <form className="card" onSubmit={handleCreateDraft}>
          <div className="section-title">
            <h2>Draft a version</h2>
            <span className="tag">admin only</span>
          </div>
          <p style={{ color: 'var(--muted)', marginTop: 0 }}>
            Drafts do not affect routing until they are explicitly published.
          </p>

          {error && (
            <div role="alert" className="card" style={{ color: 'var(--error)', borderRadius: 12 }}>
              {error}
            </div>
          )}
          {message && (
            <div role="status" className="card" style={{ color: 'var(--success)', borderRadius: 12 }}>
              {message}
            </div>
          )}

          <div style={{ display: 'grid', gap: 16 }}>
            <div>
              <Label htmlFor="version-name">Version name</Label>
              <Input
                id="version-name"
                value={form.name}
                onChange={(event) => setForm({ ...form, name: event.target.value })}
                required
              />
            </div>
            <div>
              <Label htmlFor="version-prompt">Prompt</Label>
              <Textarea
                id="version-prompt"
                value={form.prompt}
                onChange={(event) => setForm({ ...form, prompt: event.target.value })}
                required
                style={{ minHeight: 180 }}
              />
            </div>
            <div className="grid-2">
              <div>
                <Label htmlFor="model-provider">Provider</Label>
                <Input
                  id="model-provider"
                  value={form.provider}
                  onChange={(event) => setForm({ ...form, provider: event.target.value })}
                />
              </div>
              <div>
                <Label htmlFor="model-name">Model</Label>
                <Input
                  id="model-name"
                  value={form.model}
                  onChange={(event) => setForm({ ...form, model: event.target.value })}
                />
              </div>
              <div>
                <Label htmlFor="model-temperature">Temperature</Label>
                <Input
                  id="model-temperature"
                  type="number"
                  min="0"
                  max="2"
                  step="0.1"
                  value={form.temperature}
                  onChange={(event) => setForm({ ...form, temperature: event.target.value })}
                />
              </div>
              <div>
                <Label htmlFor="model-max-tokens">Max tokens</Label>
                <Input
                  id="model-max-tokens"
                  type="number"
                  min="1"
                  step="1"
                  value={form.maxTokens}
                  onChange={(event) => setForm({ ...form, maxTokens: event.target.value })}
                />
              </div>
            </div>

            <div>
              <Label htmlFor="tools-json">Runtime tool policy JSON</Label>
              <Textarea
                id="tools-json"
                value={form.toolsJson}
                onChange={(event) => setForm({ ...form, toolsJson: event.target.value })}
                style={{ minHeight: 220, fontFamily: 'monospace' }}
              />
              <p style={{ color: 'var(--muted)', fontSize: 12, margin: '6px 0 0' }}>
                Edit the canonical runtime_tools object here. Use [] to pin no runtime tools,
                a named list such as get_customer_by_phone or create_task to pin specific tools,
                or null to use the gateway default read allowlist.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 12, marginTop: 24, flexWrap: 'wrap' }}>
            <Button type="submit" disabled={pending || !form.name.trim() || !form.prompt.trim()}>
              <Save size={16} /> {createVersion.isPending ? 'Saving draft...' : 'Save draft'}
            </Button>
          </div>
        </form>
      )}

      <div className="card">
        <div className="section-title">
          <h2>Version history</h2>
          <span className="tag">{versions.length} versions</span>
        </div>
        {sortedVersions.length === 0 ? (
          <p style={{ color: 'var(--muted)', margin: 0 }}>
            No drafts or published versions exist for this agent yet.
          </p>
        ) : (
          <div style={{ display: 'grid', gap: 12 }}>
            {sortedVersions.map((version) => (
              <div
                key={version.id}
                data-testid={`agent-version-${version.id}`}
                className="card"
                style={{ borderRadius: 12, display: 'grid', gap: 10 }}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 12,
                    flexWrap: 'wrap',
                  }}
                >
                  <div>
                    <h3 style={{ margin: 0 }}>{version.name}</h3>
                    <p style={{ color: 'var(--muted)', margin: '4px 0 0', fontSize: 13 }}>
                      {version.id}
                    </p>
                  </div>
                  <span className="tag">
                    {version.id === agent.active_version_id ? 'active' : version.status}
                  </span>
                </div>
                <p style={{ color: 'var(--muted)', margin: 0 }}>
                  {version.prompt.slice(0, 220)}
                  {version.prompt.length > 220 ? '...' : ''}
                </p>
                <p style={{ color: 'var(--muted)', margin: 0, fontSize: 13 }}>
                  Runtime tools: {runtimePolicyText(version.tools_config)}
                </p>
                {canAdminAgent && (
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    {version.status === 'draft' && (
                      <Button
                        type="button"
                        size="sm"
                        onClick={() => handlePublish(version)}
                        disabled={pending}
                      >
                        <Rocket size={14} /> Publish
                      </Button>
                    )}
                    {version.status !== 'draft' && version.id !== agent.active_version_id && (
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => handleRollback(version)}
                        disabled={pending}
                      >
                        <History size={14} /> Roll back
                      </Button>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default AgentConfig;
