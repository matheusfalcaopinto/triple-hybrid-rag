import { FormEvent, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useCreateAgent } from '../../api/hooks/useAgents';
import { useAuth, useEstablishmentId } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';
import { Textarea } from '../../components/ui/textarea';

const AgentCreate = () => {
  const navigate = useNavigate();
  const establishmentId = useEstablishmentId();
  const { user, currentEstablishment } = useAuth();
  const canCreate = !!user?.is_superuser || currentEstablishment?.role === 'admin';
  const createAgent = useCreateAgent();
  const [form, setForm] = useState({
    name: '',
    description: '',
  });
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canCreate || !establishmentId || !form.name.trim() || createAgent.isPending) return;

    setError(null);
    try {
      const agent = await createAgent.mutateAsync({
        establishment_id: establishmentId,
        name: form.name.trim(),
        description: form.description.trim() || undefined,
      });
      navigate(`/agents/${agent.id}/config`);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Failed to create agent.');
    }
  };

  if (!establishmentId) {
    return (
      <div className="section">
        <div className="card">Select an establishment before creating an agent.</div>
      </div>
    );
  }

  if (!canCreate) {
    return (
      <div className="section">
        <div className="card">
          <h2>Read-only access</h2>
          <p>Only establishment administrators can create agents.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="section">
      <form className="card" onSubmit={handleSubmit}>
        <div className="section-title">
          <h2>Create AI agent</h2>
          <span className="tag">API-backed</span>
        </div>
        <p style={{ color: 'var(--muted)', margin: '8px 0 24px' }}>
          Creates the agent shell in the selected establishment. Prompt, model and tool policy
          drafts are configured on the agent detail screen after creation.
        </p>

        <div style={{ display: 'grid', gap: 16, maxWidth: 640 }}>
          <div>
            <Label htmlFor="agent-name">Name</Label>
            <Input
              id="agent-name"
              value={form.name}
              onChange={(event) => setForm({ ...form, name: event.target.value })}
              placeholder="Outbound qualification agent"
              required
            />
          </div>
          <div>
            <Label htmlFor="agent-description">Description</Label>
            <Textarea
              id="agent-description"
              value={form.description}
              onChange={(event) => setForm({ ...form, description: event.target.value })}
              placeholder="Summarize this agent's operational responsibility."
              style={{ minHeight: 120 }}
            />
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="card"
            style={{ color: 'var(--error)', marginTop: 16, borderRadius: 12 }}
          >
            {error}
          </div>
        )}

        <div style={{ display: 'flex', gap: 12, marginTop: 24 }}>
          <Button type="submit" disabled={createAgent.isPending || !form.name.trim()}>
            {createAgent.isPending ? 'Creating...' : 'Create agent'}
          </Button>
          <Button type="button" variant="outline" onClick={() => navigate('/agents')}>
            Cancel
          </Button>
        </div>
      </form>
    </div>
  );
};

export default AgentCreate;
