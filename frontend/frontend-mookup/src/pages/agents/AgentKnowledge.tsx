import { Link, useParams } from 'react-router-dom';
import { Button } from '../../components/ui/button';
import { Badge } from '../../components/ui/badge';

const AgentKnowledge = () => {
  const { id = '' } = useParams();

  return (
    <div className="section">
      <div className="card">
        <div className="section-title">
          <div>
            <h2>Textual knowledge</h2>
            <p style={{ color: 'var(--muted)', margin: '4px 0 0' }}>Agent {id}</p>
          </div>
          <Badge variant="warning">Provider required</Badge>
        </div>
        <p style={{ color: 'var(--muted)' }}>
          The first-launch contract does not include an in-repository RAG store. This screen is kept
          as the native pipeline entry point for a future external knowledge provider, but it does
          not show fake uploads, fake documents or fake search success.
        </p>
        <div className="card" style={{ borderRadius: 12, marginTop: 16 }}>
          <h3>Current state</h3>
          <ul style={{ color: 'var(--muted)', margin: 0, paddingLeft: 18 }}>
            <li>CRM/tool calls are available through the backend internal tool gateway.</li>
            <li>Knowledge lookup returns unavailable until a provider is configured server-side.</li>
            <li>No provider secrets are accepted from this frontend screen.</li>
          </ul>
        </div>
        <div style={{ marginTop: 20 }}>
          <Button asChild variant="outline">
            <Link to={`/agents/${id}/tools`}>Review tool pipeline</Link>
          </Button>
        </div>
      </div>
    </div>
  );
};

export default AgentKnowledge;
