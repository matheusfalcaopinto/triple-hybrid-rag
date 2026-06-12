import { useEffect, useRef } from 'react';

function OntologyReview() {
  const initialized = useRef(false);
  useEffect(() => { initialized.current = true; }, []);

  return (
    <div className="ontology-review-container" style={{ padding: 'var(--space-6)' }}>
      <h2>Ontology Review</h2>
      <p>Review and manage ontology suggestions for the knowledge graph.</p>
      <div style={{ color: 'var(--color-text-tertiary)', marginTop: 'var(--space-4)' }}>
        Ontology review panel — coming soon.
      </div>
    </div>
  );
}

export default OntologyReview;
