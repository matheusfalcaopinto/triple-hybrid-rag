/**
 * Hook for managing graph canvas configuration with localStorage persistence.
 *
 * Provides config state, preset switching, debounced persistence,
 * and graceful handling of corrupted or missing stored data.
 *
 * @module hooks/useGraphConfig
 */

import { useState, useEffect, useCallback, useRef } from 'react'

import { type GraphConfig, DEFAULT_PRESET, PRESETS } from '../types/graph'

/** localStorage key used to persist graph config. */
const STORAGE_KEY = 'thr-graph-config'

/** Debounce delay in ms before persisting incremental config changes. */
const SAVE_DEBOUNCE_MS = 300

/**
 * Minimal validation check on a parsed config object.
 * Returns true if the value is a non-null object containing at least
 * the `alphaDecay` property (used as a sanity check for GraphConfig shape).
 */
function isValidConfig(obj: unknown): obj is Record<string, unknown> {
	return typeof obj === 'object' && obj !== null && 'alphaDecay' in obj
}

/**
 * Load graph config from localStorage.
 *
 * On success the stored values are merged with the default preset so that
 * any fields missing from storage (e.g. after adding new config properties)
 * are filled in automatically.
 *
 * Returns the default preset on any error (parse failure, missing key, etc.).
 */
function loadFromStorage(): GraphConfig {
	try {
		const raw = localStorage.getItem(STORAGE_KEY)
		if (!raw) {
			return { ...PRESETS[DEFAULT_PRESET] }
		}
		const parsed = JSON.parse(raw) as unknown
		if (isValidConfig(parsed)) {
			// Spread order: defaults first so loaded values win
			return { ...PRESETS[DEFAULT_PRESET], ...parsed }
		}
		console.warn(
			'[useGraphConfig] Invalid stored config, falling back to default',
		)
		return { ...PRESETS[DEFAULT_PRESET] }
	} catch (error) {
		console.warn('[useGraphConfig] Failed to load config from localStorage:', error)
		return { ...PRESETS[DEFAULT_PRESET] }
	}
}

/**
 * Persist graph config to localStorage.
 * Silently ignores errors (e.g. quota exceeded, SSR environments).
 */
function saveToStorage(config: GraphConfig): void {
	try {
		localStorage.setItem(STORAGE_KEY, JSON.stringify(config))
	} catch (error) {
		console.error('[useGraphConfig] Failed to save config to localStorage:', error)
	}
}

/**
 * React hook for managing graph canvas configuration.
 *
 * Reads initial value from localStorage on mount, provides setters for
 * incremental updates (debounced) and preset switching (immediate), and
 * exposes a `resetToDefaults` action that clears stored state.
 *
 * @returns An object containing:
 *  - `config`         – Current graph configuration
 *  - `setConfig`      – Merge a partial update into the current config (debounced persist)
 *  - `setPreset`      – Apply a named preset from the PRESETS map immediately
 *  - `resetToDefaults`– Clear localStorage and restore the DEFAULT_PRESET
 *  - `isLoaded`       – Whether the initial load from localStorage has completed
 */
export function useGraphConfig() {
	const [config, setConfigState] = useState<GraphConfig>(loadFromStorage)
	// The lazy initialiser above runs synchronously on the first render, so by
	// the time this component is mounted the localStorage read is already
	// complete. We therefore initialise `isLoaded` to `true` and avoid the
	// `setIsLoaded(true)` call inside a useEffect (which would trigger a
	// cascading render and trip the react-hooks/set-state-in-effect rule).
	const [isLoaded] = useState(true)
	const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
	// The debounce effect below also fires once on mount with the just-loaded
	// config. We don't want to write that value straight back to localStorage
	// (the user hasn't changed anything), so we suppress the first invocation
	// with this ref. Updating a ref is allowed inside an effect.
	const isInitialMountRef = useRef(true)

	// ── Debounced persist ──────────────────────────────────────────────────
	// Whenever config changes (after initial load), schedule a debounced write
	// to localStorage. The cleanup cancels the timer on unmount or re-render.
	useEffect(() => {
		if (isInitialMountRef.current) {
			isInitialMountRef.current = false
			return
		}

		if (saveTimerRef.current !== null) {
			clearTimeout(saveTimerRef.current)
		}

		saveTimerRef.current = setTimeout(() => {
			saveToStorage(config)
			saveTimerRef.current = null
		}, SAVE_DEBOUNCE_MS)

		return () => {
			if (saveTimerRef.current !== null) {
				clearTimeout(saveTimerRef.current)
				saveTimerRef.current = null
			}
		}
	}, [config])

	/**
	 * Merge a partial configuration update into the current state.
	 * Persist is debounced (300 ms) to avoid thrashing localStorage during
	 * rapid slider/toggle adjustments.
	 */
	const setConfig = useCallback((partial: Partial<GraphConfig>) => {
		setConfigState((prev) => ({ ...prev, ...partial }))
	}, [])

	/**
	 * Apply a named preset immediately and persist without debounce.
	 * If the preset name is not found in PRESETS a warning is logged and
	 * the current config is left unchanged.
	 */
	const setPreset = useCallback((name: string) => {
		const preset = PRESETS[name]
		if (preset) {
			// Cancel any pending debounced save so it doesn't overwrite the preset
			if (saveTimerRef.current !== null) {
				clearTimeout(saveTimerRef.current)
				saveTimerRef.current = null
			}
			setConfigState(preset)
			saveToStorage(preset)
		} else {
			console.warn('[useGraphConfig] Unknown preset "%s", ignoring', name)
		}
	}, [])

	/**
	 * Clear stored config from localStorage and reset to DEFAULT_PRESET.
	 * Any pending debounced save is cancelled first.
	 */
	const resetToDefaults = useCallback(() => {
		if (saveTimerRef.current !== null) {
			clearTimeout(saveTimerRef.current)
			saveTimerRef.current = null
		}
		localStorage.removeItem(STORAGE_KEY)
		setConfigState({ ...PRESETS[DEFAULT_PRESET] })
	}, [])

	return {
		config,
		setConfig,
		setPreset,
		resetToDefaults,
		isLoaded,
	}
}
