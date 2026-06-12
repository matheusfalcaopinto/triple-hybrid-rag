/**
 * Unit tests for GraphPathSummary — renders entity→relation→entity chains,
 * shows empty/graph-disabled states, debug toggle, and metadata badges.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import type { GraphPath } from '../types';
import { GraphPathSummary } from './GraphPathSummary';

afterEach(cleanup);

function makeGraphPath(overrides: Partial<GraphPath> = {}): GraphPath {
	return {
		tenant_id: 'default',
		node_ids: ['entity-a', 'entity-b'],
		relation_ids: ['supports'],
		score: 0.87,
		source: 'chunk-001',
		...overrides,
	};
}

describe('GraphPathSummary', () => {
	it('renders entity chains from graph paths', () => {
		const paths = [makeGraphPath({
			node_ids: ['Entity A', 'Entity B'],
			relation_ids: ['supports'],
		})];
		render(<GraphPathSummary graphPaths={paths} />);

		// Should render entity names as badges
		expect(screen.getByText('Entity A')).toBeTruthy();
		expect(screen.getByText('Entity B')).toBeTruthy();
	});

	it('shows empty state when graphPaths is empty', () => {
		render(<GraphPathSummary graphPaths={[]} />);

		expect(screen.getByText('No graph paths traversed for this query.')).toBeTruthy();
	});

	it('shows graph-disabled message when graphDisabled is true and empty', () => {
		render(<GraphPathSummary graphPaths={[]} graphDisabled />);

		expect(
			screen.getByText('Graph search is disabled. Enable it in configuration to see traversal paths.'),
		).toBeTruthy();
	});

	it('renders multiple graph traversal paths', () => {
		const paths = [
			makeGraphPath({
				node_ids: ['A', 'B'],
				relation_ids: ['knows'],
			}),
			makeGraphPath({
				node_ids: ['C', 'D'],
				relation_ids: ['works_with'],
			}),
		];
		render(<GraphPathSummary graphPaths={paths} />);

		expect(screen.getByText('A')).toBeTruthy();
		expect(screen.getByText('B')).toBeTruthy();
		expect(screen.getByText('C')).toBeTruthy();
		expect(screen.getByText('D')).toBeTruthy();
	});

	it('shows traversal count in the header', () => {
		const paths = [
			makeGraphPath({ node_ids: ['A', 'B'], relation_ids: ['knows'] }),
		];
		render(<GraphPathSummary graphPaths={paths} />);

		expect(screen.getByText(/1 traversal/)).toBeTruthy();
	});

	it('shows multiple traversals count with plural', () => {
		const paths = [
			makeGraphPath({ node_ids: ['A', 'B'], relation_ids: ['knows'] }),
			makeGraphPath({ node_ids: ['C', 'D'], relation_ids: ['knows'] }),
		];
		render(<GraphPathSummary graphPaths={paths} />);

		expect(screen.getByText(/2 traversals/)).toBeTruthy();
	});

	it('renders metadata badges for chunk_id (not filtered by structuralKeys)', () => {
		const paths = [makeGraphPath({
			node_ids: ['A', 'B'],
			relation_ids: ['knows'],
			chunk_id: 'chunk-abc',
		})];
		render(<GraphPathSummary graphPaths={paths} />);

		// "chunk_id" is not in structuralKeys, so it passes through to meta
		// and gets rendered as a PathMetaBadge
		expect(screen.getByText('chunk-abc')).toBeTruthy();
	});

	it('shows debug toggle with raw JSON on click', () => {
		const paths = [makeGraphPath({
			node_ids: ['Entity A', 'Entity B'],
			relation_ids: ['supports'],
		})];
		render(<GraphPathSummary graphPaths={paths} />);

		// Click the "Debug: raw path data" summary
		const debugSummary = screen.getByText('Debug: raw path data');
		fireEvent.click(debugSummary);

		// Raw JSON pre should now be visible
		const pre = debugSummary.closest('details')?.querySelector('pre');
		expect(pre).toBeTruthy();
		expect(pre?.textContent).toContain('Entity A');
	});

	it('handles single-hop graph path (source → relation → target)', () => {
		const paths = [{
			source_entity: 'Company A',
			relation: 'acquired',
			target_entity: 'Company B',
		}] as unknown as GraphPath[];

		render(<GraphPathSummary graphPaths={paths} />);

		expect(screen.getByText('Company A')).toBeTruthy();
		expect(screen.getByText('Company B')).toBeTruthy();
	});

	it('handles simple "path" string format (A -> B -> C)', () => {
		const paths = [{ path: 'Start -> middle -> End' }] as unknown as GraphPath[];
		render(<GraphPathSummary graphPaths={paths} />);

		expect(screen.getByText('Start')).toBeTruthy();
		expect(screen.getByText('middle')).toBeTruthy();
		expect(screen.getByText('End')).toBeTruthy();
	});

	it('falls back to "Entity" for unknown entity', () => {
		const paths = [{}] as unknown as GraphPath[];
		render(<GraphPathSummary graphPaths={paths} />);

		expect(screen.getByText('Entity')).toBeTruthy();
	});

	it('applies scroll container when paths exceed maxVisiblePaths', () => {
		const paths = Array.from({ length: 10 }, (_, i) =>
			makeGraphPath({
				node_ids: [`Entity-${i}`, `Other-${i}`],
				relation_ids: ['rel'],
			}),
		);
		const { container } = render(
			<GraphPathSummary graphPaths={paths} maxVisiblePaths={5} />,
		);

		// The container should have overflowY auto
		const scrollContainer = container.querySelector('[style*="overflow-y: auto"]');
		expect(scrollContainer).toBeTruthy();
	});
});
