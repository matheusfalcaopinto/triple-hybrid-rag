import { useCallback, useEffect, useState } from "react";
import { useTenant } from "../context/useTenant";
import { useClaims } from "../hooks/useApi";
import type {
	Citation,
	Claim,
	ClaimChain,
	ClaimLinkType,
	ClaimStatus,
	EvidenceLink,
} from "../types";

type DetailTab = "evidence" | "citations" | "chains";

const STATUS_OPTIONS: { label: string; value: ClaimStatus | "all" }[] = [
	{ label: "All Statuses", value: "all" },
	{ label: "Pending", value: "pending" },
	{ label: "Review Required", value: "review_required" },
	{ label: "Approved", value: "approved" },
	{ label: "Rejected", value: "rejected" },
	{ label: "Disputed", value: "disputed" },
];

function getStatusBadgeClass(status: ClaimStatus): string {
	switch (status) {
		case "approved":
			return "badge-success";
		case "rejected":
			return "badge-error";
		case "review_required":
			return "badge-info";
		case "disputed":
			return "badge-warning";
		case "pending":
			return "";
	}
}

function getChainBadgeClass(linkType: ClaimLinkType): string {
	switch (linkType) {
		case "supports":
			return "badge-success";
		case "contradicts":
			return "badge-error";
		case "refines":
			return "badge-info";
		case "replaces":
			return "badge-warning";
		default:
			return "";
	}
}

function formatStatus(status: ClaimStatus): string {
	return status.replace(/_/g, " ");
}

function formatDate(dateStr: string | null): string {
	if (!dateStr) return "—";
	try {
		return new Date(dateStr).toLocaleDateString();
	} catch {
		return "—";
	}
}

function truncateText(text: string, maxLen: number): string {
	if (text.length <= maxLen) return text;
	return `${text.slice(0, maxLen)}…`;
}

export function ClaimEvidencePage() {
	const { tenantId } = useTenant();
	const {
		claims,
		total,
		evidence,
		citations,
		chains,
		loading,
		error,
		fetchClaims,
		fetchClaimEvidence,
		fetchClaimChains,
	} = useClaims();

	const [statusFilter, setStatusFilter] = useState<ClaimStatus | "all">("all");
	const [expandedClaimId, setExpandedClaimId] = useState<string | null>(null);
	const [detailLoading, setDetailLoading] = useState(false);
	const [activeDetailTab, setActiveDetailTab] = useState<DetailTab>("evidence");

	const loadClaims = useCallback(async () => {
		await fetchClaims(tenantId);
	}, [fetchClaims, tenantId]);

	useEffect(() => {
		loadClaims();
	}, [loadClaims]);

	const filteredClaims = claims.filter(
		(c) => statusFilter === "all" || c.status === statusFilter,
	);

	const statusCounts: Record<ClaimStatus, number> = {
		pending: 0,
		review_required: 0,
		approved: 0,
		rejected: 0,
		disputed: 0,
	};
	for (const c of claims) {
		if (c.status in statusCounts) {
			statusCounts[c.status]++;
		}
	}

	const handleExpandClaim = async (claimId: string) => {
		if (expandedClaimId === claimId) {
			setExpandedClaimId(null);
			return;
		}
		setExpandedClaimId(claimId);
		setDetailLoading(true);
		setActiveDetailTab("evidence");
		try {
			await Promise.all([
				fetchClaimEvidence(claimId, tenantId),
				fetchClaimChains(tenantId, claimId),
			]);
		} finally {
			setDetailLoading(false);
		}
	};

	const handleRetry = () => {
		setExpandedClaimId(null);
		loadClaims();
	};

	const evidenceForClaim = evidence.filter(
		(e) => e.claim_id === expandedClaimId,
	);
	const citationsForClaim = citations.filter(
		(c) => c.claim_id === expandedClaimId,
	);
	const chainsForClaim = chains.filter(
		(ch) =>
			ch.claim_id === expandedClaimId || ch.related_claim_id === expandedClaimId,
	);

	return (
		<div className="animate-fadeIn">
			<div className="page-header">
				<h2>Claims &amp; Evidence</h2>
				<p>
					Review extracted claims, linked evidence, citations, and disputed fact
					chains
				</p>
			</div>

			{/* Stats Summary */}
			<div className="stats-grid">
				<div className="stat-card">
					<div className="stat-label">Total Claims</div>
					<div className="stat-value">{total}</div>
				</div>
				<div className="stat-card">
					<div className="stat-label">Under Review</div>
					<div className="stat-value">{statusCounts.review_required}</div>
				</div>
				<div className="stat-card">
					<div className="stat-label">Approved</div>
					<div className="stat-value">{statusCounts.approved}</div>
				</div>
				<div className="stat-card">
					<div className="stat-label">Disputed</div>
					<div className="stat-value">{statusCounts.disputed}</div>
				</div>
			</div>

			{/* Error Banner */}
			{error && (
				<div
					style={{
						background: "rgba(239, 68, 68, 0.1)",
						border: "1px solid rgba(239, 68, 68, 0.3)",
						padding: "var(--space-4)",
						borderRadius: "var(--radius-lg)",
						color: "var(--color-error)",
						marginBottom: "var(--space-6)",
						display: "flex",
						justifyContent: "space-between",
						alignItems: "center",
					}}
				>
					<span>Error: {error}</span>
					<button
						type="button"
						className="btn btn-secondary btn-sm"
						onClick={handleRetry}
						style={{
							flexShrink: 0,
							marginLeft: "var(--space-4)",
						}}
					>
						↻ Retry
					</button>
				</div>
			)}

			{/* Filter Bar */}
			<div
				style={{
					display: "flex",
					gap: "var(--space-4)",
					marginBottom: "var(--space-6)",
					alignItems: "center",
					flexWrap: "wrap",
				}}
			>
				<div style={{ flex: 1, maxWidth: 280 }}>
					<select
						className="form-input"
						value={statusFilter}
						onChange={(e) =>
							setStatusFilter(e.target.value as ClaimStatus | "all")
						}
					>
						{STATUS_OPTIONS.map((opt) => (
							<option key={opt.value} value={opt.value}>
								{opt.label}
							</option>
						))}
					</select>
				</div>
				<button
					type="button"
					className="btn btn-secondary"
					onClick={loadClaims}
					disabled={loading}
				>
					↻ Refresh
				</button>
				<span
					style={{
						marginLeft: "auto",
						fontSize: "var(--text-sm)",
						color: "var(--color-text-tertiary)",
					}}
				>
					{filteredClaims.length} of {total} claims shown
				</span>
			</div>

			{/* Claims Table */}
			<div className="card">
				{loading ? (
					<div style={{ textAlign: "center", padding: "var(--space-12)" }}>
						<div className="spinner" style={{ margin: "0 auto" }} />
						<p
							style={{
								marginTop: "var(--space-4)",
								color: "var(--color-text-tertiary)",
							}}
						>
							Loading claims…
						</p>
					</div>
				) : filteredClaims.length === 0 ? (
					<div className="empty-state">
						<svg
							viewBox="0 0 24 24"
							fill="none"
							stroke="currentColor"
							strokeWidth="1.5"
							aria-hidden="true"
						>
							<title>No claims found</title>
							<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
							<polyline points="14 2 14 8 20 8" />
							<line x1="16" y1="13" x2="8" y2="13" />
							<line x1="16" y1="17" x2="8" y2="17" />
						</svg>
						<p>
							No claims found. Claims are generated during document ingestion
							with entity extraction enabled.
						</p>
					</div>
				) : (
					<div className="table-container">
						<table className="table">
							<thead>
								<tr>
									<th>Claim</th>
									<th>Subject</th>
									<th>Predicate</th>
									<th>Object</th>
									<th>Status</th>
									<th>Confidence</th>
									<th>Created</th>
								</tr>
							</thead>
							<tbody>
								{filteredClaims.map((claim: Claim) => (
									<tr
										key={claim.claim_id}
										onClick={() => handleExpandClaim(claim.claim_id)}
										style={{
											cursor: "pointer",
											backgroundColor:
												expandedClaimId === claim.claim_id
													? "var(--color-bg-tertiary)"
													: undefined,
										}}
									>
										<td>
											<div
												style={{
													fontWeight: 500,
													maxWidth: 360,
												}}
											>
												{expandedClaimId === claim.claim_id ? "▼" : "▶"}{" "}
												{truncateText(claim.text, 100)}
											</div>
										</td>
										<td>
											<span
												style={{
													fontSize: "var(--text-sm)",
													color: "var(--color-text-secondary)",
												}}
											>
												{truncateText(claim.subject || "—", 30)}
											</span>
										</td>
										<td>
											<span
												style={{
													fontSize: "var(--text-sm)",
													color: "var(--color-accent-primary)",
													fontWeight: 500,
												}}
											>
												{truncateText(claim.predicate || "—", 30)}
											</span>
										</td>
										<td>
											<span
												style={{
													fontSize: "var(--text-sm)",
													color: "var(--color-text-secondary)",
												}}
											>
												{truncateText(claim.object_value || "—", 30)}
											</span>
										</td>
										<td>
											<span
												className={`badge ${getStatusBadgeClass(claim.status)}`}
											>
												{formatStatus(claim.status)}
											</span>
										</td>
										<td>
											<div
												style={{
													display: "flex",
													alignItems: "center",
													gap: "var(--space-2)",
													minWidth: 100,
												}}
											>
												<div className="progress-bar" style={{ flex: 1 }}>
													<div
														className="progress-bar-fill"
														style={{
															width: `${Math.round(claim.confidence * 100)}%`,
														}}
													/>
												</div>
												<span
													style={{
														fontSize: "var(--text-xs)",
														color: "var(--color-text-tertiary)",
														whiteSpace: "nowrap",
													}}
												>
													{Math.round(claim.confidence * 100)}%
												</span>
											</div>
										</td>
										<td
											style={{
												fontSize: "var(--text-sm)",
												color: "var(--color-text-tertiary)",
											}}
										>
											{formatDate(claim.created_at)}
										</td>
									</tr>
								))}
							</tbody>
						</table>
					</div>
				)}

				{/* Expanded Claim Details */}
				{expandedClaimId && (
					<div
						className="card"
						style={{
							marginTop: "var(--space-4)",
							borderLeft: "4px solid var(--color-accent-primary)",
							animation: "fadeIn 0.2s ease-out",
						}}
					>
						{detailLoading ? (
							<div
								style={{
									textAlign: "center",
									padding: "var(--space-8)",
								}}
							>
								<div className="spinner" style={{ margin: "0 auto" }} />
								<p
									style={{
										marginTop: "var(--space-3)",
										color: "var(--color-text-secondary)",
									}}
								>
									Loading claim details…
								</p>
							</div>
						) : (
							<>
								{/* Detail Header */}
								<div
									style={{
										display: "flex",
										justifyContent: "space-between",
										alignItems: "center",
										marginBottom: "var(--space-4)",
										paddingBottom: "var(--space-3)",
										borderBottom: "1px solid var(--color-border)",
									}}
								>
									<div>
										<h3
											style={{
												margin: 0,
												fontSize: "var(--text-lg)",
												fontFamily: "var(--font-family)",
											}}
										>
											Claim Details
										</h3>
										<p
											style={{
												margin: 0,
												fontSize: "var(--text-sm)",
												color: "var(--color-text-tertiary)",
											}}
										>
											{claims.find((c) => c.claim_id === expandedClaimId)?.text ||
												`${expandedClaimId.slice(0, 8)}…`}
										</p>
									</div>
									<button
										type="button"
										className="btn btn-secondary btn-sm"
										onClick={() => setExpandedClaimId(null)}
									>
										✕ Close
									</button>
								</div>

								{/* Detail Sub-Tabs */}
								<div
									className="tabs"
									style={{ marginBottom: "var(--space-4)" }}
								>
									<button
										type="button"
										className={`tab ${activeDetailTab === "evidence" ? "active" : ""}`}
										onClick={() => setActiveDetailTab("evidence")}
									>
										🔗 Evidence ({evidenceForClaim.length})
									</button>
									<button
										type="button"
										className={`tab ${activeDetailTab === "citations" ? "active" : ""}`}
										onClick={() => setActiveDetailTab("citations")}
									>
										📎 Citations ({citationsForClaim.length})
									</button>
									<button
										type="button"
										className={`tab ${activeDetailTab === "chains" ? "active" : ""}`}
										onClick={() => setActiveDetailTab("chains")}
									>
										⛓ Claim Chains ({chainsForClaim.length})
									</button>
								</div>

								{/* Evidence Tab */}
								{activeDetailTab === "evidence" && (
									<div
										style={{
											maxHeight: "400px",
											overflowY: "auto",
										}}
									>
										{evidenceForClaim.length === 0 ? (
											<p
												style={{
													color: "var(--color-text-tertiary)",
													textAlign: "center",
													padding: "var(--space-6)",
												}}
											>
												No evidence linked to this claim.
											</p>
										) : (
											<div
												style={{
													display: "flex",
													flexDirection: "column",
													gap: "var(--space-3)",
												}}
											>
												{evidenceForClaim.map((ev: EvidenceLink) => (
													<div
														key={ev.evidence_id}
														style={{
															padding: "var(--space-4)",
															backgroundColor: "var(--color-bg-tertiary)",
															borderRadius: "var(--radius-md)",
															border: "1px solid var(--color-border)",
														}}
													>
														<div
															style={{
																display: "flex",
																justifyContent: "space-between",
																alignItems: "flex-start",
																marginBottom: "var(--space-2)",
																gap: "var(--space-3)",
															}}
														>
															<div
																style={{
																	fontSize: "var(--text-sm)",
																	fontWeight: 600,
																	color: "var(--color-accent-primary)",
																}}
															>
																Document: {ev.document_id ? `${ev.document_id.slice(0, 8)}…` : "Unknown"}
															</div>
															{ev.confidence != null && (
																<span
																	className="badge badge-info"
																	style={{ flexShrink: 0 }}
																>
																	{Math.round(ev.confidence * 100)}% confidence
																</span>
															)}
														</div>
														<blockquote
															style={{
																margin: 0,
																padding: "var(--space-3)",
																backgroundColor: "var(--color-bg-primary)",
																borderRadius: "var(--radius-sm)",
																borderLeft:
																	"3px solid var(--color-accent-primary)",
																fontSize: "var(--text-sm)",
																color: "var(--color-text-secondary)",
																fontStyle: "italic",
															}}
														>
															&ldquo;{ev.quote_text}&rdquo;
														</blockquote>
														{ev.source_url && (
															<div
																style={{
																	marginTop: "var(--space-2)",
																	fontSize: "var(--text-xs)",
																	color: "var(--color-text-tertiary)",
																}}
															>
																Source:{" "}
																<span
																	style={{
																		fontFamily: "var(--font-mono)",
																	}}
																>
																	{truncateText(ev.source_url, 80)}
																</span>
															</div>
														)}
													</div>
												))}
											</div>
										)}
									</div>
								)}

								{/* Citations Tab */}
								{activeDetailTab === "citations" && (
									<div
										style={{
											maxHeight: "400px",
											overflowY: "auto",
										}}
									>
										{citationsForClaim.length === 0 ? (
											<p
												style={{
													color: "var(--color-text-tertiary)",
													textAlign: "center",
													padding: "var(--space-6)",
												}}
											>
												No citations linked to this claim.
											</p>
										) : (
											<div className="table-container">
												<table className="table">
													<thead>
														<tr>
															<th>Citation Text</th>
															<th>Document</th>
															<th>Page</th>
															<th>Created</th>
														</tr>
													</thead>
													<tbody>
														{citationsForClaim.map((cit: Citation) => (
															<tr key={cit.citation_id}>
																<td
																	style={{
																		maxWidth: 400,
																	}}
																>
																	<span
																		style={{
																			fontSize: "var(--text-sm)",
																			fontStyle: "italic",
																		}}
																	>
																		&ldquo;
																		{truncateText(cit.text, 120)}
																		&rdquo;
																	</span>
																</td>
																<td>
																	<span className="badge badge-info">
																		{cit.source_document_id ? `${cit.source_document_id.slice(0, 8)}…` : "Unknown"}
																	</span>
																</td>
																<td>
																	{cit.page_number != null
																		? cit.page_number
																		: "—"}
																</td>
																<td
																	style={{
																		fontSize: "var(--text-sm)",
																		color: "var(--color-text-tertiary)",
																	}}
																>
																	{formatDate(cit.created_at)}
																</td>
															</tr>
														))}
													</tbody>
												</table>
											</div>
										)}
									</div>
								)}

								{/* Claim Chains Tab */}
								{activeDetailTab === "chains" && (
									<div
										style={{
											maxHeight: "400px",
											overflowY: "auto",
										}}
									>
										{chainsForClaim.length === 0 ? (
											<p
												style={{
													color: "var(--color-text-tertiary)",
													textAlign: "center",
													padding: "var(--space-6)",
												}}
											>
												No claim chains for this claim.
											</p>
										) : (
											<div
												style={{
													display: "flex",
													flexDirection: "column",
													gap: "var(--space-3)",
												}}
											>
												{chainsForClaim.map((chain: ClaimChain) => {
											const isSource = chain.claim_id === expandedClaimId;
											const relatedClaimId = isSource
												? chain.related_claim_id
												: chain.claim_id;
													const relatedClaim = claims.find(
														(c) => c.claim_id === relatedClaimId,
													);
													return (
														<div
															key={chain.chain_id}
															style={{
																padding: "var(--space-4)",
																backgroundColor: "var(--color-bg-tertiary)",
																borderRadius: "var(--radius-md)",
																display: "flex",
																alignItems: "center",
																gap: "var(--space-3)",
																flexWrap: "wrap",
															}}
														>
															<span
																className={`badge ${getChainBadgeClass(chain.link_type)}`}
															>
																{chain.link_type}
															</span>
															{isSource ? (
																<span
																	style={{
																		fontSize: "var(--text-xs)",
																		color: "var(--color-text-tertiary)",
																	}}
																>
																	Supporting claim
																</span>
															) : (
																<span
																	style={{
																		fontSize: "var(--text-xs)",
																		color: "var(--color-text-tertiary)",
																	}}
																>
																	Derived from claim
																</span>
															)}
															<span
																style={{
																	fontSize: "var(--text-sm)",
																	fontWeight: 500,
																	color: "var(--color-text-primary)",
																	flex: 1,
																}}
															>
																{relatedClaim
															? truncateText(relatedClaim.text, 100)
															: relatedClaimId
																? `${relatedClaimId.slice(0, 8)}…`
																: "Unlinked claim"}
															</span>
															{chain.confidence != null && (
																<span
																	style={{
																		fontSize: "var(--text-xs)",
																		color: "var(--color-text-tertiary)",
																		fontFamily: "var(--font-mono)",
																	}}
																>
																	{Math.round(chain.confidence * 100)}% confidence
																</span>
															)}
														</div>
													);
												})}
											</div>
										)}
									</div>
								)}
							</>
						)}
					</div>
				)}
			</div>
		</div>
	);
}
