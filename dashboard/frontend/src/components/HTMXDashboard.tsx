import React from 'react';
import { getApiBase } from '../context/tenantHelpers';

const HTMXDashboard: React.FC = () => {
  const htmxBaseUrl = import.meta.env.VITE_API_BASE_URL || getApiBase().replace('/api', '');

  return (
    <div className="htmx-dashboard-container" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <h2>HTMX Dashboard</h2>
      <p>Server-rendered dashboard views via HTMX</p>
      <iframe
        src={`${htmxBaseUrl}/htmx/`}
        style={{ flex: 1, border: 'none', width: '100%', minHeight: '600px' }}
        title="HTMX Dashboard"
      />
    </div>
  );
};

export default HTMXDashboard;
