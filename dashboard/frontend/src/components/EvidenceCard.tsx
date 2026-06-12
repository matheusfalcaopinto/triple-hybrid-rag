import { useState } from 'react';
import type { EvidenceItem } from '../types';
import { RedactedText } from './RedactedText';

type ExtraEvidenceFields = {
	span_start?: number | null;
	span_end?: number | null;
	created_at?: string | null;
};

interface EvidenceCardProps {
	evidence: EvidenceItem & ExtraEvidenceFields;
	highlighted?: boolean;
	onClick?: () => void;
}

const SNIPPET_MAX = 300;

function labelFromId(id: string | null | undefined): string {
	if (!id) return 'Evidence';
	const last = id.split(/[-_]/).pop() ?? id;
	return `E${last.length > 12 ? last.slice(-8) : last}`;
}

function formatDate(raw: string | null | undefined): string {
	if (!raw) return '';
	try {
		return new Date(raw).toLocaleDateString('en-US', {
			year: 'numeric',
			month: 'short',
			day: 'numeric',
		});
	} catch {
		return raw;
	}
}

export function EvidenceCard({ evidence, highlighted, onClick }: EvidenceCardProps) {
	const [expanded, setExpanded] = useState(false);

	const snippet = evidence.quote_text || '';
	const isLong = snippet.length > SNIPPET_MAX;
	const displaySnippet = expanded ? snippet : snippet.slice(0, SNIPPET_MAX);
	const confidence = evidence.weight ?? 0;

	const evidenceLabel = labelFromId(evidence.evidence_id);

	const confidenceClass =
		confidence >= 0.7 ? 'badge-success' : confidence >= 0.4 ? 'badge-warning' : 'badge-error';

	const hasSpanInfo = evidence.span_start != null || evidence.span_end != null;
	const hasDate = !!evidence.created_at;
	const hasFooter =
		evidence.document_id != null || evidence.chunk_id != null || hasSpanInfo || hasDate;

	const cardClassNames = `card${highlighted ? ' highlighted-card' : ''}`;

	const inner = (
		<>
			<div className="card-header">
				<div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
					<span className="badge badge-purple">{evidenceLabel}</span>

					{evidence.document_id && (
						<span className="badge badge-info">
							<RedactedText text={evidence.document_id} maxLength={16} />
						</span>
					)}

					<span className={`badge ${confidenceClass}`}>
						{Math.round(confidence * 100)}%
					</span>
				</div>
			</div>

			<div className="card-content">
				<p className="evidence-source-ref">
					{evidence.document_id ? (
						<>
							Doc:{' '}
							<RedactedText text={evidence.document_id} maxLength={40} />
							{evidence.chunk_id && (
								<>
									{' · '}
									Chunk: <RedactedText text={evidence.chunk_id} maxLength={20} />
								</>
							)}
						</>
					) : (
						<span className="evidence-source-ref-empty">No source document</span>
					)}
				</p>

				<div className="result-text">
					<RedactedText text={displaySnippet} />
					{isLong && !expanded && <span> </span>}
				</div>

				{isLong && (
					<button
						type="button"
						className="btn btn-sm btn-secondary"
						style={{ marginTop: 'var(--space-2)' }}
						onClick={(e) => {
							e.stopPropagation();
							setExpanded(!expanded);
						}}
					>
						{expanded ? 'Show less' : 'Show more'}
					</button>
				)}

				<div style={{ marginTop: 'var(--space-4)' }}>
					<div className="evidence-confidence-label">
						<span>Confidence</span>
						<span>{Math.round(confidence * 100)}%</span>
					</div>
					<div className="progress-bar">
						<div
							className="progress-bar-fill"
							style={{ width: `${Math.round(confidence * 100)}%` }}
						/>
					</div>
				</div>
			</div>

			{hasFooter && (
				<div className="evidence-footer">
					{(evidence.document_id != null || evidence.chunk_id != null) && (
						<span>
							{evidence.document_id && (
								<RedactedText text={`Doc: ${evidence.document_id}`} maxLength={28} />
							)}
							{evidence.chunk_id && (
								<>
									{' · '}
									<RedactedText text={`Ch: ${evidence.chunk_id}`} maxLength={18} />
								</>
							)}
						</span>
					)}

					{hasSpanInfo && (
						<span>
							{evidence.span_start != null && evidence.span_end != null
								? `Span: ${evidence.span_start}–${evidence.span_end}`
								: evidence.span_start != null
									? `Start: ${evidence.span_start}`
									: `End: ${evidence.span_end}`}
						</span>
					)}

					{hasDate && (
						<span className="evidence-footer-date">
							{formatDate(evidence.created_at)}
						</span>
					)}
				</div>
			)}

			<details className="evidence-debug">
				<summary>Debug: Raw JSON</summary>
				<pre className="evidence-debug-json">
					{JSON.stringify(evidence, null, 2)}
				</pre>
			</details>
		</>
	);

	if (onClick) {
		return (
			<button
				type="button"
				className={`${cardClassNames} evidence-card-btn`}
				onClick={onClick}
			>
				{inner}
			</button>
		);
	}

	return <div className={cardClassNames}>{inner}</div>;
}
