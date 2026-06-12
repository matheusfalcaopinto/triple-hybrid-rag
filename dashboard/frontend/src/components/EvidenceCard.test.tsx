/**
 * Unit tests for EvidenceCard — renders evidence items with confidence bars,
 * expand/collapse snippet, optional onClick, and highlighted state.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import type { EvidenceItem } from '../types';
import { EvidenceCard } from './EvidenceCard';

afterEach(cleanup);

function makeEvidence(overrides: Partial<EvidenceItem & { span_start?: number | null; span_end?: number | null; created_at?: string | null }> = {}): EvidenceItem & { span_start?: number | null; span_end?: number | null; created_at?: string | null } {
	return {
		evidence_id: 'ev-001',
		document_id: 'doc-abc',
		chunk_id: 'chunk-xyz',
		quote_text: 'This is a sample quoted text from the evidence.',
		weight: 0.85,
		span_start: 10,
		span_end: 42,
		created_at: '2026-06-01T12:00:00Z',
		...overrides,
	};
}

describe('EvidenceCard', () => {
	it('renders with basic mock data', () => {
		const evidence = makeEvidence();
		render(<EvidenceCard evidence={evidence} />);

		// Evidence label derived from id (ev-001 → split on '-' pop '001' → E001)
		expect(screen.getByText('E001')).toBeTruthy();
		// Document id rendered in header badge and source ref
		const docMatches = screen.getAllByText('doc-abc');
		expect(docMatches.length).toBeGreaterThanOrEqual(1);
		// Quote text visible (also in debug JSON, so use getAllByText)
		const snippetMatches = screen.getAllByText(/sample quoted text/);
		expect(snippetMatches.length).toBeGreaterThanOrEqual(1);
	});

	it('renders empty state when document_id is null', () => {
		const evidence = makeEvidence({ document_id: null });
		render(<EvidenceCard evidence={evidence} />);

		expect(screen.getByText('No source document')).toBeTruthy();
	});

	it('renders "Evidence" label when evidence_id is null', () => {
		const evidence = makeEvidence({ evidence_id: null });
		render(<EvidenceCard evidence={evidence} />);

		expect(screen.getByText('Evidence')).toBeTruthy();
	});

	it('applies highlighted-card class when highlighted prop is true', () => {
		const evidence = makeEvidence();
		const { container } = render(<EvidenceCard evidence={evidence} highlighted />);

		// The card container should have highlighted-card class
		const card = container.querySelector('.highlighted-card');
		expect(card).toBeTruthy();
	});

	it('does NOT apply highlighted-card class when highlighted is false/undefined', () => {
		const evidence = makeEvidence();
		const { container } = render(<EvidenceCard evidence={evidence} />);

		const card = container.querySelector('.highlighted-card');
		expect(card).toBeNull();
	});

	it('shows confidence badge-success for weight >= 0.7', () => {
		const evidence = makeEvidence({ weight: 0.95 });
		const { container } = render(<EvidenceCard evidence={evidence} />);

		expect(container.querySelector('.badge-success')).toBeTruthy();
	});

	it('shows confidence badge-warning for weight 0.4–0.7', () => {
		const evidence = makeEvidence({ weight: 0.55 });
		const { container } = render(<EvidenceCard evidence={evidence} />);

		expect(container.querySelector('.badge-warning')).toBeTruthy();
	});

	it('shows confidence badge-error for weight < 0.4', () => {
		const evidence = makeEvidence({ weight: 0.2 });
		const { container } = render(<EvidenceCard evidence={evidence} />);

		expect(container.querySelector('.badge-error')).toBeTruthy();
	});

	it('renders as a button when onClick is provided', () => {
		const evidence = makeEvidence();
		const handleClick = vi.fn();
		render(<EvidenceCard evidence={evidence} onClick={handleClick} />);

		const btn = screen.getByRole('button');
		fireEvent.click(btn);
		expect(handleClick).toHaveBeenCalledTimes(1);
	});

	it('applies evidence-card-btn class when onClick is provided', () => {
		const evidence = makeEvidence();
		const { container } = render(<EvidenceCard evidence={evidence} onClick={vi.fn()} />);

		expect(container.querySelector('.evidence-card-btn')).toBeTruthy();
	});

	it('does not render as a button when onClick is absent', () => {
		const evidence = makeEvidence();
		render(<EvidenceCard evidence={evidence} />);

		expect(screen.queryByRole('button')).toBeNull();
	});

	it('shows "Show more" button for long snippets', () => {
		const evidence = makeEvidence({ quote_text: 'A'.repeat(350) });
		render(<EvidenceCard evidence={evidence} />);

		expect(screen.getByText('Show more')).toBeTruthy();
	});

	it('expands snippet on "Show more" click and collapses on "Show less"', () => {
		const evidence = makeEvidence({ quote_text: 'A'.repeat(350) });
		render(<EvidenceCard evidence={evidence} />);

		const showMore = screen.getByText('Show more');
		fireEvent.click(showMore);

		expect(screen.getByText('Show less')).toBeTruthy();

		const showLess = screen.getByText('Show less');
		fireEvent.click(showLess);

		expect(screen.getByText('Show more')).toBeTruthy();
	});

	it('does not show expand button for short snippets', () => {
		const evidence = makeEvidence({ quote_text: 'Short text' });
		render(<EvidenceCard evidence={evidence} />);

		expect(screen.queryByText('Show more')).toBeNull();
		expect(screen.queryByText('Show less')).toBeNull();
	});

	it('renders footer with span info', () => {
		const evidence = makeEvidence({ span_start: 5, span_end: 100 });
		render(<EvidenceCard evidence={evidence} />);

		expect(screen.getByText(/Span: 5–100/)).toBeTruthy();
	});

	it('renders footer date when created_at is present', () => {
		const evidence = makeEvidence({ created_at: '2026-06-01T12:00:00Z' });
		render(<EvidenceCard evidence={evidence} />);

		// Date should be formatted in the footer
		const footerDate = document.querySelector('.evidence-footer-date');
		expect(footerDate).toBeTruthy();
		expect(footerDate?.textContent).toContain('2026');
	});

	it('hides footer when all optional fields are null', () => {
		const evidence = makeEvidence({
			document_id: null,
			chunk_id: null,
			span_start: null,
			span_end: null,
			created_at: null,
		});
		const { container } = render(<EvidenceCard evidence={evidence} />);

		expect(container.querySelector('.evidence-footer')).toBeNull();
	});
});
