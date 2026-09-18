import { useCallback, useEffect, useMemo, useState } from 'react';

import { tenantRequestHeaders } from '../hooks/apiUtils';
import { fetchApi } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';

interface OntologySuggestion {
  id: string;
  label: string;
  label_kind: 'entity' | 'relation' | string;
  normalized_label: string;
  definition: string | null;
  examples: string[];
  confidence: number;
  status: string;
  source: string;
  domain: string | null;
  created_at: string | null;
}

interface SuggestionsResponse {
  suggestions: OntologySuggestion[];
}

interface LabelsResponse {
  entity_labels: string[];
  relation_labels: string[];
}

interface InduceResponse extends SuggestionsResponse {
  sampled_chunks: number;
  policy: { decision?: string; reason?: string };
}

function confidenceLabel(confidence: number): string {
  return `${Math.round(confidence * 100)}%`;
}

function kindBadge(kind: string): string {
  return kind === 'entity' ? 'badge-info' : 'badge-purple';
}

function OntologyReview() {
  const { tenantId } = useTenant();
  const [statusFilter, setStatusFilter] = useState('pending');
  const [collection, setCollection] = useState('general');
  const [sampleLimit, setSampleLimit] = useState(20);
  const [suggestions, setSuggestions] = useState<OntologySuggestion[]>([]);
  const [labels, setLabels] = useState<LabelsResponse>({ entity_labels: [], relation_labels: [] });
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [reason, setReason] = useState('approved by ontology review');
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const headers = useMemo(() => tenantRequestHeaders(tenantId), [tenantId]);
  const selected = suggestions.find((suggestion) => suggestion.id === selectedId) ?? suggestions[0] ?? null;

  const loadLabels = useCallback(async () => {
    const data = await fetchApi<LabelsResponse>('/v1/ontology/labels', { headers });
    setLabels(data);
  }, [headers]);

  const loadSuggestions = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const query = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : '';
      const data = await fetchApi<SuggestionsResponse>(`/v1/ontology/suggestions${query}`, { headers });
      setSuggestions(data.suggestions || []);
      setSelectedId((current) => (
        data.suggestions.some((suggestion) => suggestion.id === current)
          ? current
          : data.suggestions[0]?.id ?? null
      ));
      await loadLabels();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load ontology suggestions');
      setSuggestions([]);
    } finally {
      setLoading(false);
    }
  }, [headers, loadLabels, statusFilter]);

  useEffect(() => {
    void Promise.resolve().then(loadSuggestions);
  }, [loadSuggestions]);

  const induceSuggestions = useCallback(async () => {
    setLoading(true);
    setMessage(null);
    setError(null);
    try {
      const data = await fetchApi<InduceResponse>('/v1/ontology/suggestions/induce', {
        method: 'POST',
        headers,
        body: JSON.stringify({ collection, sample_limit: sampleLimit }),
      });
      setSuggestions(data.suggestions || []);
      setSelectedId(data.suggestions[0]?.id ?? null);
      setMessage(`Sampled ${data.sampled_chunks} chunks; policy ${data.policy?.decision ?? 'unknown'}.`);
      await loadLabels();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to induce ontology suggestions');
    } finally {
      setLoading(false);
    }
  }, [collection, headers, loadLabels, sampleLimit]);

  const approveSuggestion = useCallback(async () => {
    if (!selected) return;
    setLoading(true);
    setMessage(null);
    setError(null);
    try {
      await fetchApi(`/v1/ontology/suggestions/${encodeURIComponent(selected.id)}/approve`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ reason }),
      });
      setMessage(`${selected.label} approved.`);
      await loadSuggestions();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to approve suggestion');
    } finally {
      setLoading(false);
    }
  }, [headers, loadSuggestions, reason, selected]);

  return (
    <div className="animate-fadeIn">
      <div className="page-header review-queue-header">
        <div>
          <h2>Ontology Review</h2>
          <p>Review induced labels before they are promoted into graph policy.</p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={loadSuggestions} disabled={loading}>
          Refresh
        </button>
      </div>

      <div className="card review-queue-controls">
        <label className="form-group">
          <span className="form-label">Status</span>
          <select className="form-input" value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
            <option value="pending">Pending</option>
            <option value="approved">Approved</option>
            <option value="">All</option>
          </select>
        </label>
        <label className="form-group">
          <span className="form-label">Collection</span>
          <input className="form-input" value={collection} onChange={(event) => setCollection(event.target.value)} />
        </label>
        <label className="form-group">
          <span className="form-label">Sample Limit</span>
          <input
            className="form-input"
            type="number"
            min={1}
            max={100}
            value={sampleLimit}
            onChange={(event) => setSampleLimit(Number(event.target.value) || 1)}
          />
        </label>
        <button type="button" className="btn btn-primary" onClick={induceSuggestions} disabled={loading}>
          Induce
        </button>
      </div>

      {(error || message) && (
        <div className={`config-alert ${error ? 'config-alert-error' : 'config-alert-success'}`}>
          {error || message}
        </div>
      )}

      <div className="review-queue-layout">
        <section className="card review-queue-list" aria-label="Ontology suggestions">
          <div className="card-header">
            <div>
              <h3>Suggestions</h3>
              <p className="review-queue-muted">{suggestions.length} item(s) for {tenantId}</p>
            </div>
            {loading && <span className="spinner review-queue-spinner" />}
          </div>
          {suggestions.length === 0 ? (
            <div className="empty-state">No ontology suggestions match this filter.</div>
          ) : (
            <div className="review-queue-items">
              {suggestions.map((suggestion) => (
                <button
                  key={suggestion.id}
                  type="button"
                  className={`review-queue-item ${selected?.id === suggestion.id ? 'active' : ''}`}
                  onClick={() => setSelectedId(suggestion.id)}
                >
                  <span className="review-queue-fact">{suggestion.label}</span>
                  <span className="review-queue-meta">
                    <span className={`badge ${kindBadge(suggestion.label_kind)}`}>{suggestion.label_kind}</span>
                    <span>{confidenceLabel(suggestion.confidence)}</span>
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>

        <section className="card review-queue-detail" aria-label="Selected ontology suggestion">
          {!selected ? (
            <div className="empty-state">Select a suggestion to inspect and approve it.</div>
          ) : (
            <>
              <div className="card-header">
                <div>
                  <h3>{selected.label}</h3>
                  <p className="review-queue-muted">{selected.normalized_label}</p>
                </div>
                <span className="badge badge-info">{selected.status}</span>
              </div>
              <div className="review-queue-detail-grid">
                <div>
                  <span className="review-queue-label">Kind</span>
                  <span>{selected.label_kind}</span>
                </div>
                <div>
                  <span className="review-queue-label">Source</span>
                  <span>{selected.source}</span>
                </div>
                <div>
                  <span className="review-queue-label">Domain</span>
                  <span>{selected.domain ?? 'general'}</span>
                </div>
              </div>
              {selected.definition && <p>{selected.definition}</p>}
              {selected.examples.length > 0 && (
                <div className="review-queue-muted">
                  Examples: {selected.examples.join(', ')}
                </div>
              )}
              <label className="form-group review-queue-reason">
                <span className="form-label">Approval Reason</span>
                <textarea className="form-input" value={reason} onChange={(event) => setReason(event.target.value)} />
              </label>
              <button
                type="button"
                className="btn btn-primary"
                onClick={approveSuggestion}
                disabled={loading || selected.status === 'approved'}
              >
                Approve
              </button>
            </>
          )}
        </section>
      </div>

      <div className="card" style={{ marginTop: 'var(--space-4)' }}>
        <div className="card-header">
          <div>
            <h3>Approved Labels</h3>
            <p className="review-queue-muted">
              {labels.entity_labels.length} entity labels, {labels.relation_labels.length} relation labels
            </p>
          </div>
        </div>
        <pre className="analytics-result-json">{JSON.stringify(labels, null, 2)}</pre>
      </div>
    </div>
  );
}

export default OntologyReview;
