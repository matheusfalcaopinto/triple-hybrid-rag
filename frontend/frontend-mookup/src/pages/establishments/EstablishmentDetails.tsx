import { Loader2 } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import { useEstablishment } from '../../api/hooks/useEstablishments';
import { Button } from '../../components/ui/button';
import { config } from '../../config';

function renderCountMetric(value: number | undefined) {
  if (typeof value === 'number') {
    return value.toLocaleString();
  }
  return 'Unavailable';
}

const EstablishmentDetails = () => {
  const { id = '' } = useParams();
  const { data: establishment, isLoading, isError } = useEstablishment(id);

  if (isLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', justifyContent: 'center', padding: 40 }}>
          <Loader2 className="animate-spin" size={32} />
        </div>
      </div>
    );
  }

  if (isError || !establishment) {
    return (
      <div className="section">
        <div className="card" style={{ color: 'var(--error)' }}>
          Unable to load this establishment from the control-plane API.
        </div>
      </div>
    );
  }

  return (
    <div className="section">
      <div className="card">
        <div className="section-title">
          <h2>{establishment.name}</h2>
          <span className="tag">
            {establishment.is_active ? 'Active' : 'Inactive'}
          </span>
        </div>
        <p style={{ color: 'var(--muted)', margin: 0 }}>
          {establishment.timezone} · {establishment.billing_plan || 'No billing plan'} ·{' '}
          {establishment.billing_status || establishment.subscription_status || 'No billing status'}
        </p>
        <p style={{ color: 'var(--muted)', marginBottom: 0 }}>
          Account-wide establishment overview. Viewing this page does not change your active workspace.
        </p>
      </div>

      <div className="card">
        <div className="tabs">
          <Button variant="secondary" className="tab active">Overview</Button>
          <Button asChild variant="ghost" className="tab">
            <Link to={`/establishments/${establishment.id}/members`}>Members</Link>
          </Button>
          <Button asChild variant="ghost" className="tab">
            <Link to="/agents">Agents</Link>
          </Button>
          {config.enableMockData ? (
            <Button asChild variant="ghost" className="tab">
              <Link to={`/establishments/${establishment.id}/billing`}>Billing</Link>
            </Button>
          ) : (
            <Button
              variant="ghost"
              className="tab"
              disabled
              title="Billing is not available in the current control-plane contract"
            >
              Billing unavailable
            </Button>
          )}
        </div>
        <div className="section" style={{ paddingTop: 12 }}>
          <div className="grid-3">
            <div className="card" style={{ borderRadius: 12 }}>
              <h3>Agents</h3>
              <div className="metric">{renderCountMetric(establishment.agent_count)}</div>
              <span className="kpi-trend">
                {typeof establishment.agent_count === 'number'
                  ? 'From control-plane API'
                  : 'Agent count unavailable'}
              </span>
            </div>
            <div className="card" style={{ borderRadius: 12 }}>
              <h3>Members</h3>
              <div className="metric">{renderCountMetric(establishment.member_count)}</div>
              <span className="kpi-trend">
                {typeof establishment.member_count === 'number'
                  ? 'Tenant membership'
                  : 'Member count unavailable'}
              </span>
            </div>
            <div className="card" style={{ borderRadius: 12 }}>
              <h3>Monthly cost</h3>
              <div className="metric">
                {typeof establishment.monthly_cost === 'number'
                  ? `$${establishment.monthly_cost.toFixed(2)}`
                  : 'Unavailable'}
              </div>
              <span className="kpi-trend">
                {typeof establishment.monthly_cost === 'number'
                  ? 'Reported by backend'
                  : 'Cost contract unavailable'}
              </span>
            </div>
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <div className="section-title">
              <h3>Launch surface</h3>
              <Button asChild variant="secondary" size="sm">
                <Link to="/agents">Open agents</Link>
              </Button>
            </div>
            <p style={{ color: 'var(--muted)', margin: 0 }}>
              Establishment details show only data returned by the control-plane. Billing,
              settings and agent management actions remain API-backed pages or explicit future work.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default EstablishmentDetails;
