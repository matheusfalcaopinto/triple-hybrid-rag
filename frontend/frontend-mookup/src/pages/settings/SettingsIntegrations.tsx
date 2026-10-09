import { useState } from 'react';
import {
  AlertCircle,
  Bot,
  Calendar,
  Cloud,
  Link,
  Loader2,
  Mail,
  MessageSquare,
  Phone,
} from 'lucide-react';
import {
  useAvailableIntegrations,
  useCreateConnection,
  useIntegrationConnections,
} from '../../api/hooks/useIntegrations';
import { useEstablishmentId } from '../../contexts/AuthContext';
import { Badge } from '../../components/ui/badge';
import { Button } from '../../components/ui/button';
import type { Integration } from '../../api/types';

const getIntegrationIcon = (type: string) => {
  switch (type) {
    case 'calendar':
      return <Calendar size={20} />;
    case 'crm':
      return <Cloud size={20} />;
    case 'voice':
      return <Phone size={20} />;
    case 'llm':
      return <Bot size={20} />;
    case 'sms':
      return <MessageSquare size={20} />;
    case 'email':
      return <Mail size={20} />;
    default:
      return <Link size={20} />;
  }
};

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return 'Integration operation failed';
}

const SettingsIntegrations = () => {
  const establishmentId = useEstablishmentId();
  const [selectedIntegration, setSelectedIntegration] = useState<Integration | null>(null);
  const { data: integrations, isLoading: integrationsLoading, error: integrationsError } =
    useAvailableIntegrations();
  const {
    data: connections,
    isLoading: connectionsLoading,
    error: connectionsError,
  } = useIntegrationConnections(establishmentId);
  const createConnection = useCreateConnection(establishmentId);
  const isLoading = integrationsLoading || connectionsLoading;

  const getConnection = (integrationId: string) =>
    connections?.find((connection) => connection.integration_id === integrationId);

  const handleConnect = (integration: Integration) => {
    if (!establishmentId) return;
    createConnection.mutate({
      type: integration.type,
      display_name: integration.name,
    });
  };

  if (!establishmentId) {
    return (
      <div className="section">
        <div className="card">Select an establishment before managing integrations.</div>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="section">
        <div
          className="card"
          style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '48px' }}
        >
          <Loader2 className="animate-spin" size={32} style={{ color: 'var(--primary)' }} />
          <span style={{ marginLeft: 12 }}>Loading integrations...</span>
        </div>
      </div>
    );
  }

  const loadError = integrationsError || connectionsError;

  return (
    <div className="section">
      <div className="section-title">
        <div>
          <h2>Integrations</h2>
          <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>
            Backend contract: catalog plus establishment-scoped connections. New connections stay
            unavailable until the capability is enabled server-side.
          </p>
        </div>
        <Badge variant="outline">{establishmentId}</Badge>
      </div>

      {loadError && (
        <div
          className="card"
          style={{ display: 'flex', alignItems: 'center', gap: 12, color: 'var(--danger)' }}
        >
          <AlertCircle size={20} />
          <span>{errorMessage(loadError)}</span>
        </div>
      )}

      {createConnection.error && (
        <div className="card" style={{ color: 'var(--danger)' }}>
          Connect failed: {errorMessage(createConnection.error)}
        </div>
      )}

      {connections && connections.length > 0 && (
        <div style={{ marginBottom: 24 }}>
          <h3 style={{ marginBottom: 16 }}>Connected</h3>
          <div className="card-grid">
            {connections.map((connection) => (
              <div key={connection.id} className="card" style={{ borderRadius: 16 }}>
                <div className="section-title">
                  <h3 style={{ margin: 0 }}>{connection.display_name}</h3>
                  <Badge variant={connection.is_enabled ? 'success' : 'warning'}>
                    {connection.status}
                  </Badge>
                </div>
                <p style={{ color: 'var(--muted)', margin: '8px 0' }}>
                  {connection.integration_type || connection.integration_id}
                </p>
                {connection.last_error && (
                  <p style={{ color: 'var(--danger)', fontSize: 13 }}>{connection.last_error}</p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <div>
        <h3 style={{ marginBottom: 16 }}>Available integrations</h3>
        <div className="card-grid">
          {integrations?.map((integration) => {
            const connection = getConnection(integration.id);
            return (
              <div
                key={integration.id}
                className="card"
                style={{ borderRadius: 16, cursor: 'pointer', opacity: integration.is_active ? 1 : 0.65 }}
                onClick={() => setSelectedIntegration(integration)}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
                  <div
                    style={{
                      width: 40,
                      height: 40,
                      borderRadius: 8,
                      background: 'var(--primary-light)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color: 'var(--primary)',
                    }}
                  >
                    {getIntegrationIcon(integration.type)}
                  </div>
                  <div>
                    <h3 style={{ margin: 0 }}>{integration.name}</h3>
                    <Badge variant="outline">{integration.category}</Badge>
                  </div>
                </div>
                <p style={{ color: 'var(--muted)', margin: '8px 0 12px' }}>
                  {integration.description || integration.auth_type}
                </p>
                <Button
                  type="button"
                  variant="outline"
                  onClick={(event) => {
                    event.stopPropagation();
                    handleConnect(integration);
                  }}
                  disabled={!integration.is_active || Boolean(connection) || createConnection.isPending}
                >
                  {createConnection.isPending ? (
                    <Loader2 className="animate-spin" size={14} style={{ marginRight: 4 }} />
                  ) : (
                    <Link size={14} style={{ marginRight: 4 }} />
                  )}
                  {connection ? 'Configured' : 'Connect'}
                </Button>
              </div>
            );
          })}
        </div>
      </div>

      {selectedIntegration && (
        <div className="card" style={{ marginTop: 24 }}>
          <div className="section-title">
            <h3>{selectedIntegration.name}</h3>
            <Button type="button" variant="ghost" size="sm" onClick={() => setSelectedIntegration(null)}>
              Close
            </Button>
          </div>
          <div className="grid-2">
            <div>
              <small>Type</small>
              <strong>{selectedIntegration.type}</strong>
            </div>
            <div>
              <small>Auth</small>
              <strong>{selectedIntegration.auth_type}</strong>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default SettingsIntegrations;
