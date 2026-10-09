import { FormEvent, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useCreateCampaign } from '../../api/hooks/useCampaigns';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { Label } from '../../components/ui/label';
import type { CallChannel, CallProvider, CampaignCreate } from '../../api/types';

const CampaignNew = () => {
  const navigate = useNavigate();
  const establishmentId = useEstablishmentId();
  const createCampaign = useCreateCampaign();
  const [form, setForm] = useState({
    name: '',
    agent_id: '',
    agent_version_id: '',
    provider: 'twilio' as CallProvider,
    channel: 'pstn' as CallChannel,
    from_e164: '',
    calls_per_minute: 2,
    max_concurrent: 2,
    timezone: 'UTC',
    days: 'mon,tue,wed,thu,fri',
    start: '09:00',
    end: '18:00',
  });

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!establishmentId) return;
    const payload: CampaignCreate = {
      establishment_id: establishmentId,
      name: form.name,
      agent_id: form.agent_id,
      agent_version_id: form.agent_version_id || undefined,
      provider: form.provider,
      channel: form.channel,
      from_e164: form.from_e164 || undefined,
      pace: {
        calls_per_minute: form.calls_per_minute,
        max_concurrent: form.max_concurrent,
      },
      schedule: {
        timezone: form.timezone,
        days: form.days
          .split(',')
          .map((day) => day.trim())
          .filter(Boolean),
        start: form.start,
        end: form.end,
      },
    };
    const campaign = await createCampaign.mutateAsync(payload);
    navigate(`/campaigns/${campaign.id}`);
  };

  return (
    <div className="section">
      <form className="card" style={{ maxWidth: 720, display: 'grid', gap: 16 }} onSubmit={submit}>
        <div className="section-title">
          <h2>New campaign</h2>
        </div>
        {!establishmentId && (
          <div className="card" style={{ color: 'var(--danger)', borderRadius: 12 }}>
            Select an establishment before creating a campaign.
          </div>
        )}
        <div>
          <Label htmlFor="campaign-name">Name</Label>
          <Input
            id="campaign-name"
            value={form.name}
            onChange={(event) => setForm({ ...form, name: event.target.value })}
            required
          />
        </div>
        <div className="grid-2">
          <div>
            <Label htmlFor="campaign-agent">Agent ID</Label>
            <Input
              id="campaign-agent"
              value={form.agent_id}
              onChange={(event) => setForm({ ...form, agent_id: event.target.value })}
              required
            />
          </div>
          <div>
            <Label htmlFor="campaign-version">Agent Version ID</Label>
            <Input
              id="campaign-version"
              value={form.agent_version_id}
              onChange={(event) => setForm({ ...form, agent_version_id: event.target.value })}
              placeholder="optional"
            />
          </div>
        </div>
        <div className="grid-2">
          <div>
            <Label htmlFor="campaign-provider">Provider</Label>
            <select
              id="campaign-provider"
              value={form.provider}
              onChange={(event) =>
                setForm({ ...form, provider: event.target.value as CallProvider })
              }
            >
              <option value="twilio">Twilio</option>
              <option value="meta">Meta</option>
              <option value="fake">Fake</option>
            </select>
          </div>
          <div>
            <Label htmlFor="campaign-channel">Channel</Label>
            <select
              id="campaign-channel"
              value={form.channel}
              onChange={(event) =>
                setForm({ ...form, channel: event.target.value as CallChannel })
              }
            >
              <option value="pstn">PSTN</option>
              <option value="whatsapp">WhatsApp</option>
              <option value="browser">Browser</option>
            </select>
          </div>
        </div>
        <div>
          <Label htmlFor="campaign-from">Caller ID</Label>
          <Input
            id="campaign-from"
            placeholder="+15550001000"
            value={form.from_e164}
            onChange={(event) => setForm({ ...form, from_e164: event.target.value })}
          />
        </div>
        <div className="grid-2">
          <div>
            <Label htmlFor="campaign-cpm">Calls per minute</Label>
            <Input
              id="campaign-cpm"
              type="number"
              min={1}
              max={2}
              value={form.calls_per_minute}
              onChange={(event) =>
                setForm({ ...form, calls_per_minute: Number(event.target.value) })
              }
            />
          </div>
          <div>
            <Label htmlFor="campaign-concurrent">Max concurrent</Label>
            <Input
              id="campaign-concurrent"
              type="number"
              min={1}
              max={2}
              value={form.max_concurrent}
              onChange={(event) =>
                setForm({ ...form, max_concurrent: Number(event.target.value) })
              }
            />
          </div>
        </div>
        <div className="grid-2">
          <div>
            <Label htmlFor="campaign-timezone">Timezone</Label>
            <Input
              id="campaign-timezone"
              value={form.timezone}
              onChange={(event) => setForm({ ...form, timezone: event.target.value })}
            />
          </div>
          <div>
            <Label htmlFor="campaign-days">Days</Label>
            <Input
              id="campaign-days"
              value={form.days}
              onChange={(event) => setForm({ ...form, days: event.target.value })}
            />
          </div>
        </div>
        <div className="grid-2">
          <div>
            <Label htmlFor="campaign-start">Start</Label>
            <Input
              id="campaign-start"
              value={form.start}
              onChange={(event) => setForm({ ...form, start: event.target.value })}
            />
          </div>
          <div>
            <Label htmlFor="campaign-end">End</Label>
            <Input
              id="campaign-end"
              value={form.end}
              onChange={(event) => setForm({ ...form, end: event.target.value })}
            />
          </div>
        </div>
        {createCampaign.isError && (
          <div className="card" style={{ color: 'var(--danger)', borderRadius: 12 }}>
            Campaign creation failed: {createCampaign.error.message}
          </div>
        )}
        <div style={{ display: 'flex', gap: 8 }}>
          <Button
            type="submit"
            disabled={!establishmentId || !form.name || !form.agent_id || createCampaign.isPending}
          >
            {createCampaign.isPending ? 'Creating...' : 'Create campaign'}
          </Button>
          <Button type="button" variant="outline" onClick={() => navigate('/campaigns')}>
            Cancel
          </Button>
        </div>
      </form>
    </div>
  );
};

export default CampaignNew;
