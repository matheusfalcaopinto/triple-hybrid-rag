import { Link } from 'react-router-dom';
import { Ban, Loader2, Megaphone, Pause, Play, RotateCcw } from 'lucide-react';
import {
  useCampaigns,
  useCancelCampaign,
  usePauseCampaign,
  useResumeCampaign,
  useStartCampaign,
} from '../../api/hooks/useCampaigns';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Badge } from '../../components/ui/badge';
import type { Campaign } from '../../api/types';

const completionRate = (campaign: Campaign) => {
  const total = campaign.total_leads || 0;
  return total ? Math.round(((campaign.leads_completed || 0) / total) * 100) : 0;
};

const CampaignsList = () => {
  const establishmentId = useEstablishmentId();
  const { data, isLoading, error } = useCampaigns(undefined, establishmentId);
  const startCampaign = useStartCampaign();
  const pauseCampaign = usePauseCampaign();
  const resumeCampaign = useResumeCampaign();
  const cancelCampaign = useCancelCampaign();
  const campaigns = data?.items ?? [];
  const mutationError =
    startCampaign.error || pauseCampaign.error || resumeCampaign.error || cancelCampaign.error;

  return (
    <div className="section">
      <div className="section-title">
        <h2>
          <Megaphone size={20} style={{ marginRight: 8 }} />
          Campaigns
        </h2>
        <Button asChild>
          <Link to="/campaigns/new">New campaign</Link>
        </Button>
      </div>

      {!establishmentId && (
        <div className="card" style={{ color: 'var(--muted)' }}>
          Select an establishment to manage campaigns.
        </div>
      )}

      {isLoading && (
        <div className="card" style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          <Loader2 className="animate-spin" size={18} />
          Loading campaigns...
        </div>
      )}

      {error && (
        <div className="card" style={{ color: 'var(--danger)' }}>
          Campaigns are unavailable for this establishment: {error.message}
        </div>
      )}
      {mutationError && (
        <div className="card" style={{ color: 'var(--danger)' }}>
          Campaign action failed: {mutationError.message}
        </div>
      )}

      <div className="grid-2">
        {campaigns.map((campaign) => (
          <div key={campaign.id} className="card">
            <div className="section-title">
              <div>
                <h3 style={{ margin: 0 }}>{campaign.name}</h3>
                <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>
                  Agent {campaign.agent_id}
                </p>
              </div>
              <Badge>{campaign.status}</Badge>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
              <Badge variant="outline">provider:{campaign.provider}</Badge>
              <Badge variant="outline">channel:{campaign.channel}</Badge>
              {campaign.from_e164 && <Badge variant="outline">{campaign.from_e164}</Badge>}
            </div>
            <div className="grid-3" style={{ marginTop: 16 }}>
              <div>
                <small>Total leads</small>
                <strong>{campaign.total_leads ?? 0}</strong>
              </div>
              <div>
                <small>Contacted</small>
                <strong>{campaign.leads_contacted ?? 0}</strong>
              </div>
              <div>
                <small>Completed</small>
                <strong>{campaign.leads_completed ?? 0}</strong>
              </div>
            </div>
            <p style={{ color: 'var(--muted)', margin: '12px 0 0' }}>
              Completion rate: {completionRate(campaign)}%
            </p>
            <div style={{ display: 'flex', gap: 8, marginTop: 16, flexWrap: 'wrap' }}>
              <Button asChild variant="secondary" size="sm">
                <Link to={`/campaigns/${campaign.id}`}>Open</Link>
              </Button>
              {campaign.status !== 'running' && campaign.status !== 'completed' && campaign.status !== 'cancelled' && (
                <Button variant="outline" size="sm" onClick={() => startCampaign.mutate(campaign.id)}>
                  <Play size={14} />
                  Start
                </Button>
              )}
              {campaign.status === 'running' && (
                <Button variant="outline" size="sm" onClick={() => pauseCampaign.mutate(campaign.id)}>
                  <Pause size={14} />
                  Pause
                </Button>
              )}
              {campaign.status === 'paused' && (
                <Button variant="outline" size="sm" onClick={() => resumeCampaign.mutate(campaign.id)}>
                  <RotateCcw size={14} />
                  Resume
                </Button>
              )}
              {campaign.status !== 'completed' && campaign.status !== 'cancelled' && (
                <Button variant="destructive" size="sm" onClick={() => cancelCampaign.mutate(campaign.id)}>
                  <Ban size={14} />
                  Cancel
                </Button>
              )}
            </div>
          </div>
        ))}
        {!isLoading && campaigns.length === 0 && (
          <div className="card" style={{ color: 'var(--muted)' }}>
            No campaigns returned for this establishment.
          </div>
        )}
      </div>
    </div>
  );
};

export default CampaignsList;
