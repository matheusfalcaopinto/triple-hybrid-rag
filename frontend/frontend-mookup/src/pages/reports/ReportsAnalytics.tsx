import { useState } from 'react';
import { AlertCircle, BarChart3, Loader2 } from 'lucide-react';
import { useOperationalReport } from '../../api/hooks/useReports';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Badge } from '../../components/ui/badge';

function renderBreakdown(value: unknown) {
  if (!value) return <p style={{ color: 'var(--muted)' }}>No data returned.</p>;
  if (Array.isArray(value)) {
    return (
      <div style={{ display: 'grid', gap: 8 }}>
        {value.map((item, index) => (
          <div key={index} className="list-row">
            <code>{JSON.stringify(item)}</code>
          </div>
        ))}
      </div>
    );
  }
  if (typeof value === 'object') {
    return (
      <div style={{ display: 'grid', gap: 8 }}>
        {Object.entries(value as Record<string, unknown>).map(([key, item]) => (
          <div key={key} className="list-row">
            <span>{key}</span>
            <Badge variant="outline">{String(item)}</Badge>
          </div>
        ))}
      </div>
    );
  }
  return <p>{String(value)}</p>;
}

const ReportsAnalytics = () => {
  const establishmentId = useEstablishmentId();
  const [days, setDays] = useState<7 | 30 | 90>(30);
  const { data, isLoading, error, refetch } = useOperationalReport(
    { establishment_id: establishmentId ?? undefined, days },
    Boolean(establishmentId)
  );

  if (!establishmentId) {
    return (
      <div className="section">
        <div className="card" style={{ color: 'var(--muted)' }}>
          Select an establishment to load operational reports.
        </div>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 48 }}>
          <Loader2 className="animate-spin" size={32} style={{ color: 'var(--primary)' }} />
          <span style={{ marginLeft: 12 }}>Loading operational analytics...</span>
        </div>
      </div>
    );
  }

  const validTotals = data && [data.total_calls, data.completed_calls, data.failed_calls]
    .every((value) => Number.isInteger(value) && value >= 0);

  if (error || !validTotals) {
    return (
      <div className="section">
        <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 48, flexDirection: 'column', gap: 16 }}>
          <AlertCircle size={32} style={{ color: 'var(--danger)' }} />
          <span>Failed to load operational analytics: {error?.message ?? 'Incomplete report response'}</span>
          <Button onClick={() => refetch()}>Retry</Button>
        </div>
      </div>
    );
  }

  return (
    <div className="section">
      <div className="card" style={{ display: 'grid', gap: 16 }}>
        <div className="section-title">
          <h2 style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BarChart3 size={20} />
            Operational analytics
          </h2>
          <div style={{ display: 'flex', gap: 8 }}>
            {([7, 30, 90] as const).map((range) => (
              <button
                key={range}
                type="button"
                className={`tag ${days === range ? 'tag-primary' : ''}`}
                onClick={() => setDays(range)}
                style={{ cursor: 'pointer', border: 'none' }}
              >
                Last {range} days
              </button>
            ))}
          </div>
        </div>

        <div className="grid-3">
          <div className="card" style={{ borderRadius: 12 }}>
            <small>Total calls</small>
            <h3>{data.total_calls}</h3>
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <small>Completed calls</small>
            <h3>{data.completed_calls}</h3>
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <small>Failed calls</small>
            <h3>{data.failed_calls}</h3>
          </div>
        </div>

        <div className="grid-2">
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>By provider</h3>
            {renderBreakdown(data?.by_provider)}
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>By channel</h3>
            {renderBreakdown(data?.by_channel)}
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>By campaign</h3>
            {renderBreakdown(data?.by_campaign)}
          </div>
          <div className="card" style={{ borderRadius: 12 }}>
            <h3>Handoffs</h3>
            {renderBreakdown(data?.handoffs)}
          </div>
        </div>
      </div>
    </div>
  );
};

export default ReportsAnalytics;
