import { useCallback, useMemo, useRef, useState } from 'react'

import { PRESETS, DEFAULT_PRESET } from '../types/graph'
import type { GraphConfig } from '../types/graph'

interface GraphConfigDrawerProps {
	isOpen: boolean
	onClose: () => void
	config: GraphConfig
	onConfigChange: (partial: Partial<GraphConfig>) => void
	onPresetSelect: (name: string) => void
	onResetToDefaults: () => void
}

interface ParamMeta {
	key: keyof GraphConfig
	label: string
	min: number
	max: number
	step: number
}

const PHYSICS_PARAMS: ParamMeta[] = [
	{ key: 'alphaDecay', label: 'Alpha Decay', min: 0, max: 0.1, step: 0.001 },
	{ key: 'velocityDecay', label: 'Velocity Decay', min: 0, max: 1, step: 0.01 },
	{ key: 'cooldownTicks', label: 'Cooldown Ticks', min: 0, max: 500, step: 1 },
	{ key: 'warmupTicks', label: 'Warmup Ticks', min: 0, max: 100, step: 1 },
]

const LINK_PARAMS: ParamMeta[] = [
	{ key: 'linkWidth', label: 'Link Width', min: 0.5, max: 5, step: 0.1 },
	{ key: 'linkOpacity', label: 'Link Opacity', min: 0, max: 1, step: 0.01 },
	{ key: 'linkCurvature', label: 'Link Curvature', min: 0, max: 0.5, step: 0.01 },
	{ key: 'arrowLength', label: 'Arrow Length', min: 0, max: 20, step: 1 },
	{ key: 'arrowRelPos', label: 'Arrow Position', min: 0, max: 1, step: 0.01 },
	{ key: 'arrowOpacity', label: 'Arrow Opacity', min: 0, max: 1, step: 0.01 },
]

const NODE_PARAMS: ParamMeta[] = [
	{ key: 'baseRadius', label: 'Base Radius', min: 2, max: 15, step: 1 },
	{ key: 'maxRadius', label: 'Max Radius', min: 10, max: 50, step: 1 },
	{ key: 'radiusScale', label: 'Radius Scale', min: 1, max: 10, step: 1 },
	{ key: 'labelThreshold', label: 'Label Threshold', min: 0.1, max: 2, step: 0.1 },
	{ key: 'fontSize', label: 'Font Size', min: 8, max: 20, step: 1 },
]

const CAMERA_PARAMS: ParamMeta[] = [
	{ key: 'minZoom', label: 'Min Zoom', min: 0.1, max: 1, step: 0.05 },
	{ key: 'maxZoom', label: 'Max Zoom', min: 5, max: 20, step: 1 },
]

const COLOR_KEYS: { key: keyof GraphConfig; label: string }[] = [
	{ key: 'linkColor', label: 'Link Color' },
	{ key: 'arrowColor', label: 'Arrow Color' },
	{ key: 'backgroundColor', label: 'Background' },
]

function fmt(n: number, step: number): string {
	const decimals = step < 1 ? step.toString().split('.')[1]?.length ?? 0 : 0
	return n.toFixed(decimals)
}

function findMatchingPreset(config: GraphConfig): string | null {
	for (const [key, preset] of Object.entries(PRESETS)) {
		let match = true
		for (const k of Object.keys(config) as (keyof GraphConfig)[]) {
			if (config[k] !== preset[k]) {
				match = false
				break
			}
		}
		if (match) return key
	}
	return null
}

export default function GraphConfigDrawer({
	isOpen,
	onClose,
	config,
	onConfigChange,
	onPresetSelect,
	onResetToDefaults,
}: GraphConfigDrawerProps) {
	const defaultPreset = PRESETS[DEFAULT_PRESET]

	const currentPresetKey = useMemo(() => findMatchingPreset(config), [config])
	const presetValue = currentPresetKey ?? 'custom'

	const debounceTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
	const pendingValues = useRef<Record<string, number>>({})
	const [optimisticValues, setOptimisticValues] = useState<Record<string, number>>({})

	const handleSliderChange = useCallback(
		(key: keyof GraphConfig, value: string) => {
			const numVal = parseFloat(value)
			pendingValues.current[key] = numVal
			setOptimisticValues(prev => ({ ...prev, [key]: numVal }))
			if (debounceTimer.current) clearTimeout(debounceTimer.current)
			debounceTimer.current = setTimeout(() => {
				const toCommit = { ...pendingValues.current }
				pendingValues.current = {}
				setOptimisticValues({})
				onConfigChange(toCommit as unknown as Partial<GraphConfig>)
			}, 80)
		},
		[onConfigChange],
	)

	const handleNumberChange = useCallback(
		(key: keyof GraphConfig, value: string, step: number) => {
			const parsed = step < 1 ? parseFloat(value) : parseInt(value, 10)
			pendingValues.current[key] = parsed
			setOptimisticValues(prev => ({ ...prev, [key]: parsed }))
			if (debounceTimer.current) clearTimeout(debounceTimer.current)
			debounceTimer.current = setTimeout(() => {
				const toCommit = { ...pendingValues.current }
				pendingValues.current = {}
				setOptimisticValues({})
				onConfigChange(toCommit as unknown as Partial<GraphConfig>)
			}, 80)
		},
		[onConfigChange],
	)

	const handleToggleChange = useCallback(
		(key: keyof GraphConfig, checked: boolean) => {
			onConfigChange({ [key]: checked } as Partial<GraphConfig>)
		},
		[onConfigChange],
	)

	const handleColorChange = useCallback(
		(key: keyof GraphConfig, value: string) => {
			onConfigChange({ [key]: value } as Partial<GraphConfig>)
		},
		[onConfigChange],
	)

	const handlePresetChange = useCallback(
		(e: React.ChangeEvent<HTMLSelectElement>) => {
			onPresetSelect(e.target.value)
		},
		[onPresetSelect],
	)

	const isModified = useCallback(
		(key: keyof GraphConfig) => config[key] !== defaultPreset[key],
		[config, defaultPreset],
	)

	const renderSlider = (meta: ParamMeta) => {
		const val = optimisticValues[meta.key] ?? (config[meta.key] as number)
		return (
			<div key={meta.key} className="graph-drawer-param">
				<div className="graph-drawer-param-label">
					{meta.label}
					{isModified(meta.key) && (
						<span className="graph-drawer-modified-badge">Modified</span>
					)}
				</div>
				<div className="graph-drawer-param-value">
					<input
						type="range"
						min={meta.min}
						max={meta.max}
						step={meta.step}
						value={val}
						onChange={(e) => handleSliderChange(meta.key, e.target.value)}
					/>
					<input
						type="number"
						min={meta.min}
						max={meta.max}
						step={meta.step}
						value={fmt(val, meta.step)}
						onChange={(e) => handleNumberChange(meta.key, e.target.value, meta.step)}
					/>
				</div>
			</div>
		)
	}

	const renderToggle = (key: keyof GraphConfig, label: string) => {
		const checked = Boolean(config[key])
		return (
			<div key={key} className="graph-drawer-param">
				<div className="graph-drawer-param-label">
					{label}
					{isModified(key) && (
						<span className="graph-drawer-modified-badge">Modified</span>
					)}
				</div>
				<div className="graph-drawer-param-value">
					<label className="drawer-toggle">
						<input
							type="checkbox"
							className="drawer-toggle-input"
							checked={checked}
							onChange={(e) => handleToggleChange(key, e.target.checked)}
						/>
						<span className="drawer-toggle-track">
							<span className="drawer-toggle-thumb" />
						</span>
					</label>
				</div>
			</div>
		)
	}

	const renderColor = (key: keyof GraphConfig, label: string) => {
		const val = String(config[key])
		return (
			<div key={key} className="graph-drawer-param">
				<div className="graph-drawer-param-label">
					{label}
					{isModified(key) && (
						<span className="graph-drawer-modified-badge">Modified</span>
					)}
				</div>
				<div className="graph-drawer-param-value">
					<input
						type="color"
						value={val}
						onChange={(e) => handleColorChange(key, e.target.value)}
					/>
					<span
						style={{
							fontSize: 'var(--text-xs)',
							color: 'var(--color-text-tertiary)',
							fontFamily: 'var(--font-mono)',
							minWidth: '60px',
							textAlign: 'right',
						}}
					>
						{val}
					</span>
				</div>
			</div>
		)
	}

	if (!isOpen) return null

	return (
		<>
			<div className="graph-drawer-overlay visible" onClick={onClose} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onClose() } }} />
			<div className={`graph-drawer ${isOpen ? 'open' : ''}`}>
				{/* Header */}
				<div className="graph-drawer-header">
					<h3>Graph Configuration</h3>
					<button type="button" className="graph-drawer-close" onClick={onClose} aria-label="Close">
						<svg
							width="16"
							height="16"
							viewBox="0 0 24 24"
							fill="none"
							stroke="currentColor"
							strokeWidth="2"
							strokeLinecap="round"
							strokeLinejoin="round"
						>
							<title>Close</title>
							<line x1="18" y1="6" x2="6" y2="18" />
							<line x1="6" y1="6" x2="18" y2="18" />
						</svg>
					</button>
				</div>

				<div className="graph-drawer-content">
					<div className="graph-drawer-section">
						<div className="graph-drawer-section-title">Preset</div>
						<select value={presetValue} onChange={handlePresetChange}>
							{Object.entries(PRESETS).map(([key, preset]) => (
								<option key={key} value={key}>
									{preset.name}
								</option>
							))}
							<option value="custom">Custom</option>
						</select>
					</div>

					<details className="graph-drawer-section" open>
						<summary className="graph-drawer-section-title">Physics</summary>
						{PHYSICS_PARAMS.map(renderSlider)}
						{renderToggle('enableNodeDrag', 'Enable Node Drag')}
					</details>

					<details className="graph-drawer-section">
						<summary className="graph-drawer-section-title">Links</summary>
						{LINK_PARAMS.map(renderSlider)}
					</details>

					<details className="graph-drawer-section">
						<summary className="graph-drawer-section-title">Nodes</summary>
						{NODE_PARAMS.map(renderSlider)}
						{renderToggle('showLabels', 'Show Labels')}
					</details>

					<details className="graph-drawer-section">
						<summary className="graph-drawer-section-title">Colors</summary>
						{COLOR_KEYS.map(({ key, label }) => renderColor(key, label))}
					</details>

					<details className="graph-drawer-section">
						<summary className="graph-drawer-section-title">Camera</summary>
						{CAMERA_PARAMS.map(renderSlider)}
						{renderToggle('enableZoom', 'Enable Zoom')}
						{renderToggle('enablePan', 'Enable Pan')}
					</details>
				</div>

				<div className="graph-drawer-footer">
					<button type="button" className="drawer-btn drawer-btn-ghost" onClick={onResetToDefaults}>
						<svg
							width="14"
							height="14"
							viewBox="0 0 24 24"
							fill="none"
							stroke="currentColor"
							strokeWidth="2"
							strokeLinecap="round"
							strokeLinejoin="round"
						>
							<title>Reset</title>
							<polyline points="1 4 1 10 7 10" />
							<path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
						</svg>
						Reset to Defaults
					</button>
				</div>
			</div>
		</>
	)
}
