import { useState, useCallback, useEffect } from 'react';
import { API_BASE } from '../hooks/apiUtils';
import { useTenant } from '../context/useTenant';

interface ObsidianNote {
	document_id: string;
	tenant_id: string;
	collection: string;
	title: string;
	vault_id: string;
	vault_name: string;
	note_path: string;
	note_title: string;
	frontmatter: Record<string, unknown>;
	tags: string[];
	aliases: string[];
	outlinks: Array<{ target: string; alias: string | null; heading: string | null; block_id: string | null }>;
	embeds: Array<{ target: string; alias: string | null; heading: string | null; block_id: string | null }>;
	unresolved_links: Array<{ target: string; normalized_target: string }>;
	backlinks: number;
	chunk_count: number;
	graph_edge_count: number;
	created_at: string | null;
	updated_at: string | null;
}

interface SyncResult {
	job_id: string;
	status: string;
	result: Record<string, unknown>;
	graph_result: Record<string, unknown>;
	manifest: Record<string, unknown>;
	warnings?: string[];
	error?: string;
}

export function ObsidianVaultManager() {
	const { tenantId } = useTenant();
	const [vaultPath, setVaultPath] = useState('');
	const [vaultId, setVaultId] = useState('');
	const [vaultName, setVaultName] = useState('');
	const [syncStatus, setSyncStatus] = useState<SyncResult | null>(null);
	const [notes, setNotes] = useState<ObsidianNote[]>([]);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [mode, setMode] = useState<'local' | 'upload'>('local');
	const [uploadFiles, setUploadFiles] = useState<Array<{ path: string; text: string }>>([]);
	const [uploadText, setUploadText] = useState('');

	const headers = useCallback(() => ({
		'Content-Type': 'application/json',
		'X-Tenant-ID': tenantId,
		'X-Subject-ID': tenantId,
		'X-Subject-Tenants': tenantId,
	}), [tenantId]);

	const fetchNotes = useCallback(async () => {
		try {
			const response = await fetch(`${API_BASE}/v1/obsidian/notes`, { headers: headers() });
			if (response.ok) {
				const data = await response.json();
				setNotes(data.notes || []);
			}
		} catch (err) {
			console.error('ObsidianVaultManager fetchNotes failed:', err);
			// Notes fetch is non-critical
		}
	}, [headers]);

	useEffect(() => {
		fetchNotes();
	}, [fetchNotes]);

	const syncLocal = useCallback(async () => {
		setLoading(true);
		setError(null);
		setSyncStatus(null);
		try {
			const response = await fetch(`${API_BASE}/v1/obsidian/sync/local`, {
				method: 'POST',
				headers: headers(),
				body: JSON.stringify({
					vault_path: vaultPath,
					vault_id: vaultId || undefined,
					vault_name: vaultName || 'My Vault',
				}),
			});
			const data = await response.json();
			setSyncStatus(data);
			if (data.status === 'completed') {
				await fetchNotes();
			}
			if (data.warnings?.length) {
				setError(data.warnings.join('; '));
			}
		} catch (err) {
			setError(err instanceof Error ? err.message : 'Sync failed');
		} finally {
			setLoading(false);
		}
	}, [vaultPath, vaultId, vaultName, headers, fetchNotes]);

	const syncUpload = useCallback(async () => {
		setLoading(true);
		setError(null);
		setSyncStatus(null);
		try {
			const response = await fetch(`${API_BASE}/v1/obsidian/sync/upload`, {
				method: 'POST',
				headers: headers(),
				body: JSON.stringify({
					vault_id: vaultId || undefined,
					vault_name: vaultName || 'Uploaded Vault',
					files: uploadFiles,
				}),
			});
			const data = await response.json();
			setSyncStatus(data);
			if (data.status === 'completed') {
				await fetchNotes();
			}
			if (data.warnings?.length) {
				setError(data.warnings.join('; '));
			}
		} catch (err) {
			setError(err instanceof Error ? err.message : 'Sync failed');
		} finally {
			setLoading(false);
		}
	}, [vaultId, vaultName, uploadFiles, headers, fetchNotes]);

	const handleUploadParse = useCallback(() => {
		setError(null);
		try {
			const parsed = JSON.parse(uploadText);
			if (parsed.files && Array.isArray(parsed.files)) {
				setUploadFiles(parsed.files);
				setError(`Parsed ${parsed.files.length} files`);
			} else if (Array.isArray(parsed)) {
				setUploadFiles(parsed);
				setError(`Parsed ${parsed.length} files`);
			} else {
				setError('Expected JSON with a "files" array or a top-level array');
			}
		} catch (err) {
			console.error('ObsidianVaultManager parse upload JSON failed:', err);
			setError('Invalid JSON');
		}
	}, [uploadText]);

	return (
		<div className="animate-fadeIn">
			<div className="page-header">
				<h2>Obsidian Vault</h2>
				<p>Sync Obsidian notes into the RAG system for hybrid search</p>
			</div>

			{/* Mode Toggle */}
			<div className="card" style={{ marginBottom: 'var(--space-6)' }}>
				<div style={{ display: 'flex', gap: 'var(--space-2)', marginBottom: 'var(--space-4)' }}>
					<button
						className={`btn ${mode === 'local' ? 'btn-primary' : 'btn-secondary'}`}
						onClick={() => setMode('local')}
					>
						Local Vault
					</button>
					<button
						className={`btn ${mode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
						onClick={() => setMode('upload')}
					>
						Upload Snapshot
					</button>
				</div>

				{mode === 'local' ? (
					<div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
						<div>
							<label
								htmlFor="vault-path"
								style={{
									display: 'block',
									marginBottom: 'var(--space-2)',
									fontSize: 'var(--text-sm)',
									color: 'var(--color-text-secondary)',
								}}
							>
								Vault Directory Path
							</label>
							<input
								id="vault-path"
								type="text"
								className="input"
								placeholder="/path/to/your/obsidian/vault"
								value={vaultPath}
								onChange={(e) => setVaultPath(e.target.value)}
							/>
						</div>
					</div>
				) : (
					<div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
						<div>
							<label
								htmlFor="upload-json"
								style={{
									display: 'block',
									marginBottom: 'var(--space-2)',
									fontSize: 'var(--text-sm)',
									color: 'var(--color-text-secondary)',
								}}
							>
								Paste JSON snapshot ({'{"files": [{"path": "...", "text": "..."}]}'})
							</label>
							<textarea
								id="upload-json"
								className="input"
								rows={6}
								placeholder='{"files": [{"path": "note.md", "text": "# Hello World"}]}'
								value={uploadText}
								onChange={(e) => setUploadText(e.target.value)}
								style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-sm)' }}
							/>
							<button
								className="btn btn-secondary"
								onClick={handleUploadParse}
								style={{ marginTop: 'var(--space-2)' }}
							>
								Parse Files
							</button>
							{uploadFiles.length > 0 && (
								<div style={{
									marginTop: 'var(--space-2)',
									fontSize: 'var(--text-sm)',
									color: 'var(--color-text-secondary)',
								}}>
									{uploadFiles.length} file(s) loaded
								</div>
							)}
						</div>
					</div>
				)}

				<div style={{
					display: 'grid',
					gridTemplateColumns: '1fr 1fr',
					gap: 'var(--space-4)',
					marginTop: 'var(--space-4)',
				}}>
					<div>
						<label
							htmlFor="vault-id"
							style={{
								display: 'block',
								marginBottom: 'var(--space-2)',
								fontSize: 'var(--text-sm)',
								color: 'var(--color-text-secondary)',
							}}
						>
							Vault ID (optional)
						</label>
						<input
							id="vault-id"
							type="text"
							className="input"
							placeholder="my-vault"
							value={vaultId}
							onChange={(e) => setVaultId(e.target.value)}
						/>
					</div>
					<div>
						<label
							htmlFor="vault-name"
							style={{
								display: 'block',
								marginBottom: 'var(--space-2)',
								fontSize: 'var(--text-sm)',
								color: 'var(--color-text-secondary)',
							}}
						>
							Vault Name
						</label>
						<input
							id="vault-name"
							type="text"
							className="input"
							placeholder="My Obsidian Vault"
							value={vaultName}
							onChange={(e) => setVaultName(e.target.value)}
						/>
					</div>
				</div>

				<button
					className="btn btn-primary"
					onClick={mode === 'local' ? syncLocal : syncUpload}
					disabled={loading || (mode === 'local' ? !vaultPath : uploadFiles.length === 0)}
					style={{ marginTop: 'var(--space-4)' }}
				>
					{loading ? (
						<>
							<span className="spinner" style={{ width: 16, height: 16, marginRight: 'var(--space-2)' }} />
							Syncing...
						</>
					) : (
						'Sync Vault'
					)}
				</button>
			</div>

			{/* Error Display */}
			{error && (
				<div className="card" style={{
					marginBottom: 'var(--space-6)',
					borderLeft: '3px solid var(--color-error)',
				}}>
					<div style={{ color: 'var(--color-error)', fontSize: 'var(--text-sm)' }}>
						{error}
					</div>
				</div>
			)}

			{/* Sync Result */}
			{syncStatus && (
				<div className="card" style={{ marginBottom: 'var(--space-6)' }}>
					<h3 style={{ marginBottom: 'var(--space-4)' }}>
						Sync Result
						<span style={{
							marginLeft: 'var(--space-3)',
							fontSize: 'var(--text-sm)',
							padding: '2px 8px',
							borderRadius: 'var(--radius-sm)',
							background: syncStatus.status === 'completed'
								? 'rgba(34, 197, 94, 0.15)'
								: syncStatus.status === 'failed'
									? 'rgba(239, 68, 68, 0.15)'
									: 'rgba(245, 158, 11, 0.15)',
							color: syncStatus.status === 'completed'
								? 'var(--color-success)'
								: syncStatus.status === 'failed'
									? 'var(--color-error)'
									: 'var(--color-warning)',
						}}>
							{syncStatus.status}
						</span>
					</h3>
					<div style={{
						display: 'grid',
						gridTemplateColumns: 'repeat(auto-fill, minmax(160px, 1fr))',
						gap: 'var(--space-3)',
					}}>
						{syncStatus.result && Object.entries(syncStatus.result).map(([key, value]) => (
							<div key={key} className="stat-card">
								<div className="stat-label">{key.replace(/_/g, ' ')}</div>
								<div className="stat-value">{String(value)}</div>
							</div>
						))}
						{syncStatus.graph_result && Object.entries(syncStatus.graph_result).map(([key, value]) => (
							<div key={`graph-${key}`} className="stat-card">
								<div className="stat-label">graph: {key.replace(/_/g, ' ')}</div>
								<div className="stat-value">{String(value)}</div>
							</div>
						))}
					</div>
					{syncStatus.error && (
						<div style={{
							marginTop: 'var(--space-3)',
							color: 'var(--color-error)',
							fontSize: 'var(--text-sm)',
						}}>
							{syncStatus.error}
						</div>
					)}
					{syncStatus.warnings && syncStatus.warnings.filter(w => !w.includes('not enabled')).length > 0 && (
						<div style={{
							marginTop: 'var(--space-3)',
							color: 'var(--color-warning)',
							fontSize: 'var(--text-sm)',
						}}>
							{syncStatus.warnings.filter(w => !w.includes('not enabled')).join('; ')}
						</div>
					)}
				</div>
			)}

			{/* Notes List */}
			<div className="card">
				<div style={{
					display: 'flex',
					justifyContent: 'space-between',
					alignItems: 'center',
					marginBottom: 'var(--space-4)',
				}}>
					<h3>
						Synced Notes
						<span style={{
							marginLeft: 'var(--space-3)',
							fontSize: 'var(--text-sm)',
							color: 'var(--color-text-tertiary)',
						}}>
							{notes.length} total
						</span>
					</h3>
					<button className="btn btn-secondary" onClick={fetchNotes} style={{ fontSize: 'var(--text-sm)' }}>
						Refresh
					</button>
				</div>

				{notes.length === 0 ? (
					<div style={{
						padding: 'var(--space-8)',
						textAlign: 'center',
						color: 'var(--color-text-tertiary)',
					}}>
						<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"
							style={{ marginBottom: 'var(--space-4)', opacity: 0.3 }}>
							<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
							<polyline points="14 2 14 8 20 8" />
							<line x1="16" y1="13" x2="8" y2="13" />
							<line x1="16" y1="17" x2="8" y2="17" />
						</svg>
						<p>No notes synced yet. Use the sync form above to import your Obsidian vault.</p>
						<p style={{ fontSize: 'var(--text-xs)', marginTop: 'var(--space-2)' }}>
							Make sure <code>rag_obsidian_ingestion_enabled</code> is set to <code>true</code>.
						</p>
					</div>
				) : (
					<div style={{ overflowX: 'auto' }}>
						<table className="table" style={{ width: '100%' }}>
							<thead>
								<tr>
									<th>Title</th>
									<th>Path</th>
									<th>Tags</th>
									<th>Links</th>
									<th>Backlinks</th>
									<th>Chunks</th>
								</tr>
							</thead>
							<tbody>
								{notes.map((note) => (
									<tr key={note.document_id}>
										<td>
											<div style={{ fontWeight: 500 }}>{note.title || note.note_title}</div>
											{note.vault_name && (
												<div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)' }}>
													{note.vault_name}
												</div>
											)}
										</td>
										<td style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
											{note.note_path}
										</td>
										<td>
											{note.tags?.length > 0 && (
												<div style={{ display: 'flex', gap: 'var(--space-1)', flexWrap: 'wrap' }}>
													{note.tags.slice(0, 3).map((tag) => (
														<span key={tag} style={{
															padding: '1px 6px',
															borderRadius: 'var(--radius-sm)',
															background: 'rgba(99, 102, 241, 0.15)',
															color: 'var(--color-accent-primary)',
															fontSize: 'var(--text-xs)',
														}}>
															{tag}
														</span>
													))}
													{note.tags.length > 3 && (
														<span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)' }}>
															+{note.tags.length - 3}
														</span>
													)}
												</div>
											)}
										</td>
										<td style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
											{note.outlinks?.length || 0}
										</td>
										<td>{note.backlinks}</td>
										<td>{note.chunk_count}</td>
									</tr>
								))}
							</tbody>
						</table>
					</div>
				)}
			</div>
		</div>
	);
}
