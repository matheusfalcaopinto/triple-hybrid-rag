/**
 * Unit tests for CitationPanel — renders citation badges, handles click,
 * shows empty state, and protects against dangling (unmatched) citations.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import type { Citation } from '../types';
import { CitationPanel } from './CitationPanel';

afterEach(cleanup);

function makeCitation(overrides: Partial<Citation> = {}): Citation {
	return {
		citation_id: 'cit-001',
		claim_id: 'clm-001',
		citation_label: '[1]',
		text: 'Cited source text.',
		evidence_id: 'ev-001',
		source_document_id: 'doc-abc',
		source_chunk_id: 'chunk-xyz',
		page_number: 3,
		created_at: '2026-06-01T12:00:00Z',
		label: '[1]',
		document_id: 'doc-abc',
		chunk_id: 'chunk-xyz',
		quoted_text: 'Relevant quotation from the source.',
		source_title: 'Source Document Title',
		evidence_links: [
			{
				evidence_id: 'ev-link-001',
				quote_text: 'Supporting quote text.',
				weight: 0.92,
				document_id: 'doc-abc',
				chunk_id: null,
			},
		],
		...overrides,
	};
}

describe('CitationPanel', () => {
	const defaultCitedLabels = ['[1]', '[2]'];
	const handleClick = vi.fn();

	it('renders all citations as badges', () => {
		const citations = [
			makeCitation({ citation_id: 'cit-001', label: '[1]' }),
			makeCitation({ citation_id: 'cit-002', label: '[2]' }),
		];
		render(
			<CitationPanel
				citations={citations}
				citedLabels={defaultCitedLabels}
				onCitationClick={handleClick}
			/>,
		);

		expect(screen.getByText('[1]')).toBeTruthy();
		expect(screen.getByText('[2]')).toBeTruthy();
	});

	it('fires onCitationClick when a normal citation badge is clicked', () => {
		const onClick = vi.fn();
		const citations = [makeCitation({ citation_id: 'cit-001', label: '[1]' })];
		render(
			<CitationPanel
				citations={citations}
				citedLabels={defaultCitedLabels}
				onCitationClick={onClick}
			/>,
		);

		fireEvent.click(screen.getByText('[1]'));
		expect(onClick).toHaveBeenCalledWith('[1]');
	});

	it('shows empty state when citations array is empty', () => {
		render(
			<CitationPanel
				citations={[]}
				citedLabels={[]}
				onCitationClick={handleClick}
			/>,
		);

		expect(screen.getByText('No citations available for this query')).toBeTruthy();
	});

	it('renders empty state SVG when no citations', () => {
		const { container } = render(
			<CitationPanel citations={[]} citedLabels={[]} onCitationClick={handleClick} />,
		);

		// empty-state class should be present
		expect(container.querySelector('.empty-state')).toBeTruthy();
	});

	it('dangling citation (label not in citedLabels) is disabled and not clickable', () => {
		const onClick = vi.fn();
		const citations = [
			makeCitation({ citation_id: 'cit-001', label: '[orphan]' }),
		];
		render(
			<CitationPanel
				citations={citations}
				citedLabels={['[1]', '[2]']}
				onCitationClick={onClick}
			/>,
		);

		const badge = screen.getByText('[orphan]');
		expect(badge).toBeTruthy();

		// The badge button should be disabled
		expect(badge).toHaveProperty('disabled', true);

		// Clicking should NOT fire the callback
		fireEvent.click(badge);
		expect(onClick).not.toHaveBeenCalled();
	});

	it('dangling citation does not have badge-info class', () => {
		const citations = [
			makeCitation({ citation_id: 'cit-001', label: '[orphan]' }),
		];
		const { container } = render(
			<CitationPanel
				citations={citations}
				citedLabels={['[1]']}
				onCitationClick={handleClick}
			/>,
		);

		const badge = screen.getByText('[orphan]');
		// Dangling citations get an empty class (not badge-info)
		expect(badge.className).not.toContain('badge-info');
	});

	it('shows active citation with aria-current attribute', () => {
		const citations = [makeCitation({ citation_id: 'cit-001', label: '[1]' })];
		render(
			<CitationPanel
				citations={citations}
				citedLabels={['[1]']}
				activeCitation="[1]"
				onCitationClick={handleClick}
			/>,
		);

		const badge = screen.getByText('[1]');
		expect(badge.getAttribute('aria-current')).toBe('true');
	});

	it('expands citation detail on click to show quoted text', () => {
		const citations = [
			makeCitation({
				citation_id: 'cit-001',
				label: '[1]',
				quoted_text: 'A specific relevant quote.',
			}),
		];
		render(
			<CitationPanel
				citations={citations}
				citedLabels={['[1]']}
				onCitationClick={handleClick}
			/>,
		);

		// Click to expand
		fireEvent.click(screen.getByText('[1]'));

		// The quoted text should now be visible in the detail panel
		expect(screen.getByText(/A specific relevant quote/)).toBeTruthy();
	});

	it('shows evidence links in expanded detail view', () => {
		const citations = [
			makeCitation({
				citation_id: 'cit-001',
				label: '[1]',
				evidence_links: [
					{ evidence_id: 'ev-001', quote_text: 'Supporting evidence.', weight: 0.88, document_id: null, chunk_id: null },
				],
			}),
		];
		render(
			<CitationPanel
				citations={citations}
				citedLabels={['[1]']}
				onCitationClick={handleClick}
			/>,
		);

		fireEvent.click(screen.getByText('[1]'));

		// Evidence links section heading visible
		expect(screen.getByText('Evidence Links')).toBeTruthy();
	});
});
