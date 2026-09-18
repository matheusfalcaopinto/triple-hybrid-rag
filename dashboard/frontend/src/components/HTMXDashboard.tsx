import React from 'react';
import { useTenant } from '../context/useTenant';
import { getApiBase } from '../context/tenantHelpers';

function normalizeHtmxBaseUrl(apiBase: string): string {
  const cleanBase = apiBase.trim().replace(/\/+$/, '');
  if (cleanBase.endsWith('/api')) {
    return cleanBase.slice(0, -4);
  }
  return cleanBase;
}

const HTMXDashboard: React.FC = () => {
  const { tenantId } = useTenant();
  const htmxBaseUrl = normalizeHtmxBaseUrl(import.meta.env.VITE_API_BASE_URL || getApiBase());
  const htmxUrl = `${htmxBaseUrl}/htmx/?tenant_id=${encodeURIComponent(tenantId)}`;

  return (
    <div className="htmx-dashboard-container" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <h2>HTMX Dashboard</h2>
      <p>Server-rendered dashboard views via HTMX</p>
      <iframe
        key={tenantId}
        src={htmxUrl}
        style={{ flex: 1, border: 'none', width: '100%', minHeight: '600px' }}
        title="HTMX Dashboard"
      />
    </div>
  );
};

export default HTMXDashboard;
