import { useCallback, useEffect, useRef, useState } from 'react';

import { fetchApi } from '../hooks/useApi';

interface TraceStep {
	name: string;
	duration_ms: number;
	provider?: string;
	status: string;
}

interface TraceMetadata {
	warnings?: string[];
	channel_counts?: Record<string, number>;
	[key: string]: unknown;
}

interface TraceDetail {
	trace_id: string;
	tenant_id: string;
	query: string;
	steps: TraceStep[];
	metadata: TraceMetadata;
	created_at: string | null;
}

interface TraceResponse {
	api_version: string;
	trace: TraceDetail;
}

interface TraceDetailPanelProps {
	traceId: string;
	tenantId: string;
	onClose: () => void;
}

function statusBadgeClass(status: string): string {
	switch (status.toLowerCase()) {
		case 'success':
			return 'badge badge-success';
		case 'error':
			return 'badge badge-error';
		case 'degraded':
			return 'badge badge-warning';
		default:
			return 'badge badge-info';
	}
}

function formatDuration(ms: number): string {
	if (ms < 1) return '<1ms';
	if (ms < 1000) return `${Math.round(ms)}ms`;
	const seconds = ms / 1000;
	if (seconds < 60) return `${seconds.toFixed(1)}s`;
	return `${(seconds / 60).toFixed(1)}m`;
}

function formatTime(iso: string | null): string {
	if (!iso) return '—';
	const date = new Date(iso);
	if (Number.isNaN(date.getTime())) return iso;
	return date.toLocaleString();
}

export function TraceDetailPanel({ traceId, tenantId, onClose }: TraceDetailPanelProps) {
	const [trace, setTrace] = useState<TraceDetail | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<string | null>(null);
	const abortRef = useRef<AbortController | null>(null);

	const loadTrace = useCallback(async () => {
		// Cancel any in-flight request
		if (abortRef.current) {
			abortRef.current.abort();
		}

		const controller = new AbortController();
		abortRef.current = controller;

		setLoading(true);
		setError(null);
		setTrace(null);

		try {
			const data = await fetchApi<TraceResponse>(
				`/v1/traces/${encodeURIComponent(traceId)}`,
				{
					method: 'GET',
					headers: { 'X-Tenant-ID': tenantId },
					signal: controller.signal,
				},
			);
			// Only update state if the request wasn't aborted
			if (!controller.signal.aborted) {
				setTrace(data.trace);
			}
		} catch (err) {
			if (controller.signal.aborted) return;
			const message = err instanceof Error ? err.message : 'Failed to load trace';
			setError(message);
		} finally {
			if (!controller.signal.aborted) {
				setLoading(false);
			}
		}
	}, [traceId, tenantId]);

	useEffect(() => {
		void loadTrace();
		return () => {
			if (abortRef.current) {
				abortRef.current.abort();
			}
		};
	}, [loadTrace]);

	const handleOverlayClick = useCallback(
		(e: React.MouseEvent) => {
			if (e.target === e.currentTarget) {
				onClose();
			}
		},
		[onClose],
	);

	const handleKeyDown = useCallback(
		(e: React.KeyboardEvent) => {
			if (e.key === 'Escape') {
				onClose();
			}
		},
		[onClose],
	);

	return (
		<div
			className="modal-overlay"
			onClick={handleOverlayClick}
			onKeyDown={handleKeyDown}
			role="dialog"
			aria-modal="true"
			aria-label="Trace Detail"
		>
		{/* biome-ignore lint/a11y/noStaticElementInteractions: click-to-dismiss overlay pattern */}
		<div
			className="modal animate-fadeIn"
			style={{ maxWidth: '800px' }}
			onClick={(e) => e.stopPropagation()}
			role="presentation"
		>
				{/* Header */}
				<div className="modal-header">
					<h3>Trace Detail</h3>
					<button
						type="button"
						className="modal-close"
						onClick={onClose}
						aria-label="Close"
					>
						✕
					</button>
				</div>

				{/* Loading state */}
				{loading && (
					<div className="config-loading">
						<div className="spinner" />
						<span>Loading trace details...</span>
					</div>
				)}

				{/* Error state */}
				{error && !loading && (
					<div className="config-alert config-alert-error">
						<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
							<title>Error</title>
							<circle cx="12" cy="12" r="10" />
							<line x1="15" y1="9" x2="9" y2="15" />
							<line x1="9" y1="9" x2="15" y2="15" />
						</svg>
						{error}
					</div>
				)}

				{/* Trace content */}
				{trace && !loading && (
					<div className="animate-fadeIn" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
						{/* Trace summary */}
						<div
							style={{
								display: 'flex',
								flexDirection: 'column',
								gap: 'var(--space-3)',
								padding: 'var(--space-4)',
								background: 'var(--color-bg-tertiary)',
								borderRadius: 'var(--radius-lg)',
							}}
						>
							{/* Query */}
							<div>
								<span
									style={{
										fontSize: 'var(--text-xs)',
										fontWeight: 600,
										color: 'var(--color-text-tertiary)',
										textTransform: 'uppercase',
										letterSpacing: '0.05em',
										display: 'block',
										marginBottom: 'var(--space-1)',
									}}
								>
									Query
								</span>
								<span style={{ fontSize: 'var(--text-base)', color: 'var(--color-text-primary)' }}>
									{trace.query}
								</span>
							</div>

							{/* Trace ID and time */}
							<div style={{ display: 'flex', gap: 'var(--space-8)', flexWrap: 'wrap' }}>
								<div>
									<span
										style={{
											fontSize: 'var(--text-xs)',
											fontWeight: 600,
											color: 'var(--color-text-tertiary)',
											textTransform: 'uppercase',
											letterSpacing: '0.05em',
											display: 'block',
											marginBottom: 'var(--space-1)',
										}}
									>
										Trace ID
									</span>
									<code style={{ fontSize: 'var(--text-sm)' }}>{trace.trace_id}</code>
								</div>
								<div>
									<span
										style={{
											fontSize: 'var(--text-xs)',
											fontWeight: 600,
											color: 'var(--color-text-tertiary)',
											textTransform: 'uppercase',
											letterSpacing: '0.05em',
											display: 'block',
											marginBottom: 'var(--space-1)',
										}}
									>
										Created
									</span>
									<span style={{ fontSize: 'var(--text-sm)', color: 'var(--color-text-secondary)' }}>
										{formatTime(trace.created_at)}
									</span>
								</div>
								<div>
									<span
										style={{
											fontSize: 'var(--text-xs)',
											fontWeight: 600,
											color: 'var(--color-text-tertiary)',
											textTransform: 'uppercase',
											letterSpacing: '0.05em',
											display: 'block',
											marginBottom: 'var(--space-1)',
										}}
									>
										Steps
									</span>
									<span className="badge badge-info">{trace.steps.length}</span>
								</div>
							</div>
						</div>

						{/* Steps list */}
						{trace.steps.length > 0 && (
							<div>
								<h4
									style={{
										fontSize: 'var(--text-base)',
										fontWeight: 600,
										marginBottom: 'var(--space-3)',
									}}
								>
									Pipeline Steps
								</h4>
								<div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
										{trace.steps.map((step, idx) => (
										// biome-ignore lint/suspicious/noArrayIndexKey: steps lack stable IDs, array is stable ordered
										<div key={`${step.name}-${idx}`}
											style={{
												display: 'flex',
												alignItems: 'center',
												gap: 'var(--space-3)',
												padding: 'var(--space-3) var(--space-4)',
												background: 'var(--color-bg-tertiary)',
												borderRadius: 'var(--radius-md)',
												borderLeft: `3px solid ${
													step.status.toLowerCase() === 'success'
														? 'var(--color-success)'
														: step.status.toLowerCase() === 'error'
															? 'var(--color-error)'
															: step.status.toLowerCase() === 'degraded'
																? 'var(--color-warning)'
																: 'var(--color-accent-primary)'
												}`,
											}}
										>
											{/* Step index */}
											<span
												style={{
													width: '24px',
													height: '24px',
													display: 'flex',
													alignItems: 'center',
													justifyContent: 'center',
													fontSize: 'var(--text-xs)',
													fontWeight: 700,
													color: 'var(--color-text-tertiary)',
													background: 'var(--color-bg-elevated)',
													borderRadius: 'var(--radius-full)',
													flexShrink: 0,
												}}
											>
												{idx + 1}
											</span>

											{/* Step name */}
											<span
												style={{
													flex: 1,
													fontSize: 'var(--text-sm)',
													fontWeight: 500,
													color: 'var(--color-text-primary)',
													overflow: 'hidden',
													textOverflow: 'ellipsis',
													whiteSpace: 'nowrap',
												}}
											>
												{step.name}
											</span>

											{/* Provider (if present) */}
											{step.provider && (
												<span
													style={{
														fontSize: 'var(--text-xs)',
														color: 'var(--color-text-tertiary)',
														background: 'var(--color-bg-elevated)',
														padding: 'var(--space-1) var(--space-2)',
														borderRadius: 'var(--radius-full)',
														flexShrink: 0,
													}}
												>
													{step.provider}
												</span>
											)}

											{/* Duration */}
											<span
												style={{
													fontSize: 'var(--text-xs)',
													color: 'var(--color-text-tertiary)',
													fontFamily: 'var(--font-mono)',
													flexShrink: 0,
													minWidth: '60px',
													textAlign: 'right',
												}}
											>
												{formatDuration(step.duration_ms)}
											</span>

											{/* Status badge */}
											<span className={statusBadgeClass(step.status)}>
												{step.status}
											</span>
										</div>
									))}
								</div>
							</div>
						)}

						{/* Metadata */}
						{trace.metadata && (
							<div>
								<h4
									style={{
										fontSize: 'var(--text-base)',
										fontWeight: 600,
										marginBottom: 'var(--space-3)',
									}}
								>
									Metadata
								</h4>
								<div
									style={{
										background: 'var(--color-bg-tertiary)',
										borderRadius: 'var(--radius-lg)',
										padding: 'var(--space-4)',
										display: 'flex',
										flexDirection: 'column',
										gap: 'var(--space-4)',
									}}
								>
									{/* Warnings */}
									{trace.metadata.warnings && trace.metadata.warnings.length > 0 && (
										<div>
											<span
												style={{
													fontSize: 'var(--text-xs)',
													fontWeight: 600,
													color: 'var(--color-text-tertiary)',
													textTransform: 'uppercase',
													letterSpacing: '0.05em',
													display: 'block',
													marginBottom: 'var(--space-2)',
												}}
											>
												Warnings
											</span>
											<div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
											{trace.metadata.warnings.map((warning, idx) => (
												// biome-ignore lint/suspicious/noArrayIndexKey: warnings are simple strings without stable IDs
												<div key={idx}
														style={{
															display: 'flex',
															alignItems: 'flex-start',
															gap: 'var(--space-2)',
															padding: 'var(--space-2) var(--space-3)',
															background: 'rgba(245, 158, 11, 0.1)',
															border: '1px solid rgba(245, 158, 11, 0.2)',
															borderRadius: 'var(--radius-md)',
															fontSize: 'var(--text-sm)',
															color: 'var(--color-warning)',
														}}
													>
														<svg
															width="16"
															height="16"
															viewBox="0 0 24 24"
															fill="none"
															stroke="currentColor"
															strokeWidth="2"
															style={{ flexShrink: 0, marginTop: 1 }}
														>
															<title>Warning</title>
															<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
															<line x1="12" y1="9" x2="12" y2="13" />
															<line x1="12" y1="17" x2="12.01" y2="17" />
														</svg>
														<span>{warning}</span>
													</div>
												))}
											</div>
										</div>
									)}

									{/* Channel counts */}
									{trace.metadata.channel_counts &&
										Object.keys(trace.metadata.channel_counts).length > 0 && (
										<div>
											<span
												style={{
													fontSize: 'var(--text-xs)',
													fontWeight: 600,
													color: 'var(--color-text-tertiary)',
													textTransform: 'uppercase',
													letterSpacing: '0.05em',
													display: 'block',
													marginBottom: 'var(--space-2)',
												}}
											>
												Channel Counts
											</span>
											<div style={{ display: 'flex', gap: 'var(--space-4)', flexWrap: 'wrap' }}>
												{Object.entries(trace.metadata.channel_counts).map(
													([channel, count]) => (
														<div
															key={channel}
															style={{
																display: 'flex',
																flexDirection: 'column',
																alignItems: 'center',
																gap: 'var(--space-1)',
																padding: 'var(--space-2) var(--space-4)',
																background: 'var(--color-bg-elevated)',
																borderRadius: 'var(--radius-md)',
															}}
														>
															<span
																style={{
																	fontSize: 'var(--text-xs)',
																	color: 'var(--color-text-tertiary)',
																	textTransform: 'uppercase',
																	letterSpacing: '0.05em',
																}}
															>
																{channel}
															</span>
															<span
																style={{
																	fontSize: 'var(--text-lg)',
																	fontWeight: 700,
																	color: 'var(--color-accent-primary)',
																}}
															>
																{count}
															</span>
														</div>
													),
												)}
											</div>
										</div>
									)}
								</div>
							</div>
						)}
					</div>
				)}

				{/* Footer */}
				<div className="modal-footer">
					<button type="button" className="btn btn-secondary" onClick={onClose}>
						Close
					</button>
				</div>
			</div>
		</div>
	);
}
