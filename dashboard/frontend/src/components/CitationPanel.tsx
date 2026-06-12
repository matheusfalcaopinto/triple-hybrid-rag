import { useState } from 'react';
import type { Citation } from '../types';

export interface CitationPanelProps {
	citations: Citation[];
	citedLabels: string[];
	activeCitation?: string;
	onCitationClick: (label: string) => void;
}

function citationDisplayLabel(citation: Citation): string {
	return citation.label ?? citation.citation_label ?? '?';
}

function isDangling(citation: Citation, citedLabels: string[]): boolean {
	const label = citationDisplayLabel(citation);
	return !citedLabels.includes(label);
}

export function CitationPanel({
	citations,
	citedLabels,
	activeCitation,
	onCitationClick,
}: CitationPanelProps) {
	const [expandedLabel, setExpandedLabel] = useState<string | null>(null);

	if (citations.length === 0) {
		return (
			<div className="empty-state">
				<svg
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					strokeWidth="2"
				>
					<title>No citations</title>
					<path d="M9 12h6m-3-3v6" strokeLinecap="round" />
					<rect x="3" y="3" width="18" height="18" rx="3" />
				</svg>
				<p>No citations available for this query</p>
			</div>
		);
	}

	const toggleDetail = (label: string) => {
		setExpandedLabel(prev => (prev === label ? null : label));
	};

	const handleBadgeClick = (citation: Citation, label: string) => {
		if (isDangling(citation, citedLabels)) return;
		toggleDetail(label);
		onCitationClick(label);
	};

	return (
		<div
			style={{
				display: 'flex',
				flexDirection: 'column',
				gap: 'var(--space-3)',
			}}
		>
			<div
				style={{
					display: 'flex',
					flexWrap: 'wrap',
					gap: 'var(--space-2)',
				}}
			>
				{citations.map(citation => {
					const label = citationDisplayLabel(citation);
					const dangling = isDangling(citation, citedLabels);
					const isActive = activeCitation === label;
					const isExpanded = expandedLabel === label;

					return (
						<div
							key={citation.citation_id}
							style={{ display: 'flex', flexDirection: 'column' }}
						>
							<button
								type="button"
								className={`badge ${dangling ? '' : 'badge-info'}`}
								title={
									dangling
										? 'Citation has no matching evidence — cannot highlight'
										: `Click to view details and highlight evidence for ${label}`
								}
								disabled={dangling}
								aria-expanded={isExpanded}
								aria-current={isActive ? 'true' : undefined}
								onClick={() => handleBadgeClick(citation, label)}
								style={{
									cursor: dangling ? 'not-allowed' : 'pointer',
									opacity: dangling ? 0.5 : 1,
									border: isActive
										? '2px solid var(--color-accent-primary)'
										: '2px solid transparent',
									background: dangling
										? 'rgba(148, 163, 184, 0.1)'
										: undefined,
									color: dangling
										? 'var(--color-text-muted)'
										: undefined,
									transition: 'all var(--transition-fast)',
									fontFamily: 'var(--font-mono)',
									fontSize: 'var(--text-xs)',
									padding: 'var(--space-1) var(--space-3)',
								}}
							>
								{label}
							</button>

							{isExpanded && !dangling && (
								<div
									style={{
										marginTop: 'var(--space-2)',
										padding: 'var(--space-4)',
										background: 'var(--color-bg-glass)',
										backdropFilter: 'blur(20px)',
										border: '1px solid var(--color-border)',
										borderRadius: 'var(--radius-lg)',
										fontSize: 'var(--text-sm)',
										minWidth: 280,
										maxWidth: 400,
									}}
								>
									{/* Quoted Text */}
									{citation.quoted_text ? (
										<blockquote
											style={{
												margin: '0 0 var(--space-3) 0',
												padding: 'var(--space-3)',
												background: 'var(--color-bg-primary)',
												borderRadius: 'var(--radius-sm)',
												borderLeft:
													'3px solid var(--color-accent-primary)',
												fontSize: 'var(--text-sm)',
												color: 'var(--color-text-secondary)',
												fontStyle: 'italic',
												lineHeight: 1.5,
											}}
										>
											&ldquo;{citation.quoted_text}&rdquo;
										</blockquote>
									) : citation.text ? (
										<blockquote
											style={{
												margin: '0 0 var(--space-3) 0',
												padding: 'var(--space-3)',
												background: 'var(--color-bg-primary)',
												borderRadius: 'var(--radius-sm)',
												borderLeft:
													'3px solid var(--color-accent-primary)',
												fontSize: 'var(--text-sm)',
												color: 'var(--color-text-secondary)',
												fontStyle: 'italic',
												lineHeight: 1.5,
											}}
										>
											{citation.text}
										</blockquote>
									) : null}

									{/* Evidence Links */}
									{citation.evidence_links &&
									citation.evidence_links.length > 0 ? (
										<div
											style={{
												marginBottom: 'var(--space-3)',
											}}
										>
											<div
												style={{
													fontSize: 'var(--text-xs)',
													fontWeight: 600,
													color: 'var(--color-text-tertiary)',
													textTransform: 'uppercase',
													letterSpacing: '0.05em',
													marginBottom: 'var(--space-2)',
												}}
											>
												Evidence Links
											</div>
											<div
												style={{
													display: 'flex',
													flexDirection: 'column',
													gap: 'var(--space-2)',
												}}
											>
												{citation.evidence_links.map(
													(link, idx) => (
														<div
															key={
																link.evidence_id ??
																`link-${idx}`
															}
															style={{
																padding:
																	'var(--space-2)',
																background:
																	'var(--color-bg-secondary)',
																borderRadius:
																	'var(--radius-sm)',
																fontSize:
																	'var(--text-xs)',
															}}
														>
															{link.evidence_id && (
																<div
																	style={{
																		fontFamily:
																			'var(--font-mono)',
																		color: 'var(--color-accent-secondary)',
																		marginBottom:
																			'var(--space-1)',
																	}}
																>
																	{link.evidence_id.slice(
																		0,
																		12,
																	)}
																	…
																</div>
															)}
															{link.quote_text && (
																<div
																	style={{
																		color: 'var(--color-text-secondary)',
																		fontStyle:
																			'italic',
																		marginBottom:
																			'var(--space-1)',
																	}}
																>
																	&ldquo;
																	{link.quote_text.length >
																	120
																		? `${link.quote_text.slice(0, 120)}…`
																		: link.quote_text}
																	&rdquo;
																</div>
															)}
															{link.weight != null && (
																<span className="badge badge-info">
																	Weight:{' '}
																	{link.weight.toFixed(
																		2,
																	)}
																</span>
															)}
														</div>
													),
												)}
											</div>
										</div>
									) : null}

									{/* Metadata row: document, chunk, confidence */}
									<div
										style={{
											display: 'flex',
											flexWrap: 'wrap',
											gap: 'var(--space-2)',
											fontSize: 'var(--text-xs)',
											color: 'var(--color-text-tertiary)',
										}}
									>
										{citation.source_document_id && (
											<span
												style={{
													fontFamily: 'var(--font-mono)',
												}}
											>
												Doc:{' '}
												{citation.source_document_id.slice(
													0,
													8,
												)}
												…
											</span>
										)}
										{citation.source_chunk_id && (
											<span
												style={{
													fontFamily: 'var(--font-mono)',
												}}
											>
												Chunk:{' '}
												{citation.source_chunk_id.slice(
													0,
													8,
												)}
												…
											</span>
										)}
										{citation.page_number != null && (
											<span>
												Page:{' '}
												{citation.page_number}
											</span>
										)}
										{citation.claim_id && (
											<span
												style={{
													fontFamily: 'var(--font-mono)',
												}}
											>
												Claim:{' '}
												{citation.claim_id.slice(
													0,
													8,
												)}
												…
											</span>
										)}
									</div>
								</div>
							)}
						</div>
					);
				})}
			</div>
		</div>
	);
}
