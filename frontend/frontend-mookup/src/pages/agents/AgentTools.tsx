import { Link, useParams } from 'react-router-dom';
import { useAvailableIntegrations, useIntegrationConnections } from '../../api/hooks/useIntegrations';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Button } from '../../components/ui/button';
import { Badge } from '../../components/ui/badge';

const AgentTools = () => {
  const { id = '' } = useParams();
  const establishmentId = useEstablishmentId();
  const {
    data: integrations,
    isLoading: integrationsLoading,
    isError: integrationsError,
  } = useAvailableIntegrations();
  const { data: connections, isLoading: connectionsLoading } =
    useIntegrationConnections(establishmentId);
  const isLoading = integrationsLoading || connectionsLoading;

  return (
    <div className="section">
      <div className="section-title">
        <div>
          <h2>Connected tools</h2>
          <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>
            Agent {id} can use only tools exposed through configured control-plane integrations.
          </p>
        </div>
        <Button asChild>
          <Link to="/settings/integrations">Manage integrations</Link>
        </Button>
      </div>

      {isLoading && <div className="card">Loading integration health...</div>}

      {integrationsError && (
        <div className="card" style={{ color: 'var(--error)' }}>
          Unable to load integrations from the control-plane API.
        </div>
      )}

      {!isLoading && !integrationsError && (!integrations || integrations.length === 0) && (
        <div className="card">
          No integrations are exposed by the backend. Tool execution remains unavailable until a
          provider is configured and health checks pass.
        </div>
      )}

      {!isLoading && !integrationsError && integrations && integrations.length > 0 && (
        <div className="card-grid">
          {integrations.map((tool) => {
            const connection = connections?.find((item) => item.integration_id === tool.id);
            return (
              <div key={tool.id} className="card" style={{ borderRadius: 16 }}>
                <div className="section-title">
                  <h3>{tool.name}</h3>
                  <Badge variant={connection?.is_enabled ? 'default' : 'outline'}>
                    {connection?.is_enabled ? 'Connected' : 'Unavailable'}
                  </Badge>
                </div>
                <p style={{ color: 'var(--muted)' }}>{tool.description || tool.category}</p>
                <p style={{ color: 'var(--muted)', fontSize: 13 }}>
                  {tool.auth_type === 'oauth2' ? 'OAuth required' : 'Control-plane managed'} · Secrets are
                  managed outside this agent screen.
                </p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export default AgentTools;
