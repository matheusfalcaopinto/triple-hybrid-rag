import { Link, useParams } from 'react-router-dom';
import { Ban, Loader2, Pause, Play, RotateCcw } from 'lucide-react';
import {
  useCampaign,
  useCancelCampaign,
  usePauseCampaign,
  useResumeCampaign,
  useStartCampaign,
} from '../../api/hooks/useCampaigns';
import { Button } from '../../components/ui/button';
import { Badge } from '../../components/ui/badge';

const CampaignDetails = () => {
  const { id = '' } = useParams();
  const { data: campaign, isLoading, error } = useCampaign(id);
  const startCampaign = useStartCampaign();
  const pauseCampaign = usePauseCampaign();
  const resumeCampaign = useResumeCampaign();
  const cancelCampaign = useCancelCampaign();
  const mutationError =
    startCampaign.error || pauseCampaign.error || resumeCampaign.error || cancelCampaign.error;

  if (isLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          <Loader2 className="animate-spin" size={18} />
          Loading campaign...
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="section">
        <div className="card" style={{ color: 'var(--danger)' }}>
          Campaign unavailable: {error.message}
        </div>
      </div>
    );
  }

  if (!campaign) {
    return (
      <div className="section">
        <div className="card">Campaign not found.</div>
      </div>
    );
  }

  const successRate = campaign.total_leads
    ? Math.round(((campaign.leads_completed || 0) / campaign.total_leads) * 100)
    : 0;

  return (
    <div className="section">
      <div className="section-title">
        <div>
          <h2>{campaign.name}</h2>
          <p style={{ color: 'var(--muted)', margin: 0 }}>Campaign {campaign.id}</p>
        </div>
        <Button asChild variant="outline">
          <Link to="/campaigns">Back</Link>
        </Button>
      </div>

      {mutationError && (
        <div className="card" style={{ color: 'var(--danger)' }}>
          Campaign action failed: {mutationError.message}
        </div>
      )}

      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {campaign.status !== 'running' && campaign.status !== 'completed' && campaign.status !== 'cancelled' && (
          <Button type="button" onClick={() => startCampaign.mutate(campaign.id)}>
            <Play size={14} />
            Start
          </Button>
        )}
        {campaign.status === 'running' && (
          <Button type="button" variant="outline" onClick={() => pauseCampaign.mutate(campaign.id)}>
            <Pause size={14} />
            Pause
          </Button>
        )}
        {campaign.status === 'paused' && (
          <Button type="button" variant="outline" onClick={() => resumeCampaign.mutate(campaign.id)}>
            <RotateCcw size={14} />
            Resume
          </Button>
        )}
        {campaign.status !== 'completed' && campaign.status !== 'cancelled' && (
          <Button type="button" variant="destructive" onClick={() => cancelCampaign.mutate(campaign.id)}>
            <Ban size={14} />
            Cancel
          </Button>
        )}
      </div>

      <div className="grid-3">
        <div className="card">
          <small>Status</small>
          <h3>
            <Badge>{campaign.status}</Badge>
          </h3>
        </div>
        <div className="card">
          <small>Contacted</small>
          <h3>{campaign.leads_contacted ?? 0}</h3>
        </div>
        <div className="card">
          <small>Completed</small>
          <h3>{campaign.leads_completed ?? 0}</h3>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Stats</h3>
          <div className="grid-3">
            <div>
              <small>Total leads</small>
              <strong>{campaign.total_leads ?? 0}</strong>
            </div>
            <div>
              <small>Success rate</small>
              <strong>{successRate}%</strong>
            </div>
            <div>
              <small>Started</small>
              <strong>{campaign.started_at || 'not started'}</strong>
            </div>
          </div>
        </div>
        <div className="card">
          <h3>Delivery contract</h3>
          <div style={{ display: 'grid', gap: 8 }}>
            <div><small>Provider</small><strong>{campaign.provider}</strong></div>
            <div><small>Channel</small><strong>{campaign.channel}</strong></div>
            <div><small>Caller ID</small><strong>{campaign.from_e164 || 'default'}</strong></div>
            <div><small>Pace</small><strong>{campaign.pace_config.calls_per_minute}/min · {campaign.pace_config.max_concurrent} concurrent</strong></div>
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Schedule</h3>
        <p style={{ color: 'var(--muted)', margin: 0 }}>
          {campaign.schedule.days.join(', ')} · {campaign.schedule.start}-{campaign.schedule.end} · {campaign.schedule.timezone}
        </p>
      </div>
    </div>
  );
};

export default CampaignDetails;
