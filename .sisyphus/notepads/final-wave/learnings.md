# F3 Manual QA - Learnings

## Findings
- Graph Configuration drawer opens/closes with animation (gear button in toolbar)
- 5 collapsible sections: Physics, Links, Nodes, Colors, Camera — all with accordion <details>/<summary> pattern
- All 17 slider + spinbutton pairs sync bidirectionally
- Checkboxes hidden behind styled <label class="drawer-toggle"> overlays — clicking the invisible checkbox fails; must click the label
- localStorage key: `thr-graph-config` — updates on every change
- Preset dropdown correctly switches to "Custom" when any value deviates from selected preset
- Corruption fallback: JSON parse error is caught, defaults loaded, warning logged
- "Reset to Defaults" resets to forceDirected preset values + clears localStorage
- 3 color pickers (Link Color, Arrow Color, Background) — type="color" inputs
- Graph has 7780 nodes and 6482 edges loaded

## Architecture Notes
- useGraphConfig hook in src/hooks/useGraphConfig.ts handles localStorage load/save
- loadFromStorage function does JSON.parse with try/catch
- GraphViewer component at src/components/GraphViewer.tsx
- NO console errors during all QA scenarios (only expected corruption warnings)
