/**
 * Unit tests for TraceDetailPanel — mocks fetchApi to test loading, success,
 * error (HTTP 404), close button, and AbortController cleanup on unmount.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { TraceDetailPanel } from './TraceDetailPanel';

afterEach(cleanup);

// Mock the fetchApi module
vi.mock('../hooks/useApi', () => ({
	fetchApi: vi.fn(),
}));

import { fetchApi } from '../hooks/useApi';

const mockFetchApi = vi.mocked(fetchApi);

const validTraceResponse = {
	api_version: '1.0',
	trace: {
		trace_id: 'trace-001',
		tenant_id: 'default',
		query: 'What is the meaning of life?',
		steps: [
			{ name: 'embed', duration_ms: 45, status: 'success' },
			{ name: 'retrieve', duration_ms: 120, status: 'success' },
			{ name: 'generate', duration_ms: 850, status: 'success', provider: 'openai' },
		],
		metadata: {
			warnings: ['Graph search degraded'],
			channel_counts: { semantic: 5, lexical: 3, graph: 0 },
		},
		created_at: '2026-06-01T12:00:00Z',
	},
};

describe('TraceDetailPanel', () => {
	const onClose = vi.fn();
	const defaultProps = {
		traceId: 'trace-001',
		tenantId: 'default',
		onClose,
	};

	beforeEach(() => {
		vi.clearAllMocks();
	});

	afterEach(() => {
		vi.restoreAllMocks();
	});

	it('renders loading state initially', () => {
		// Keep fetchApi pending (never resolves)
		mockFetchApi.mockReturnValue(new Promise(() => {}));
		render(<TraceDetailPanel {...defaultProps} />);

		expect(screen.getByText('Loading trace details...')).toBeTruthy();
		expect(screen.getByText('Trace Detail')).toBeTruthy();
	});

	it('renders trace data on successful fetch', async () => {
		mockFetchApi.mockResolvedValue(validTraceResponse);

		render(<TraceDetailPanel {...defaultProps} />);

		// Wait for trace data to appear
		await waitFor(() => {
			expect(screen.getByText('What is the meaning of life?')).toBeTruthy();
		});

		// Steps rendered
		expect(screen.getByText('embed')).toBeTruthy();
		expect(screen.getByText('retrieve')).toBeTruthy();
		expect(screen.getByText('generate')).toBeTruthy();

		// Provider badge for generate step
		expect(screen.getByText('openai')).toBeTruthy();

		// Metadata warnings
		expect(screen.getByText('Graph search degraded')).toBeTruthy();

		// Channel counts
		expect(screen.getByText('semantic')).toBeTruthy();
	});

	it('renders error state on fetch rejection (HTTP 404)', async () => {
		mockFetchApi.mockRejectedValue(new Error('HTTP 404'));

		render(<TraceDetailPanel {...defaultProps} />);

		await waitFor(() => {
			expect(screen.getByText('HTTP 404')).toBeTruthy();
		});

		// Close button still visible in error state
		expect(screen.getByText('Close')).toBeTruthy();
	});

	it('renders error state for non-HTTP errors', async () => {
		mockFetchApi.mockRejectedValue(new Error('Network error'));

		render(<TraceDetailPanel {...defaultProps} />);

		await waitFor(() => {
			expect(screen.getByText('Network error')).toBeTruthy();
		});
	});

	it('fires onClose when close button is clicked', async () => {
		mockFetchApi.mockResolvedValue(validTraceResponse);

		render(<TraceDetailPanel {...defaultProps} />);

		// Wait for content to load then click close
		await waitFor(() => {
			expect(screen.getByText('What is the meaning of life?')).toBeTruthy();
		});

		const closeButtons = screen.getAllByText('Close');
		// There are two close buttons: the header X-button and the footer Close button
		// Use the footer Close button (type button with class btn)
		const footerClose = closeButtons[closeButtons.length - 1];
		fireEvent.click(footerClose);
		expect(onClose).toHaveBeenCalledTimes(1);
	});

	it('fires onClose when X button is clicked', async () => {
		mockFetchApi.mockResolvedValue(validTraceResponse);

		render(<TraceDetailPanel {...defaultProps} />);

		await waitFor(() => {
			expect(screen.getByText('What is the meaning of life?')).toBeTruthy();
		});

		// The X button (modal-close) has aria-label "Close"
		const xButton = screen.getByLabelText('Close');
		fireEvent.click(xButton);
		expect(onClose).toHaveBeenCalledTimes(1);
	});

	it('exposes AbortController and aborts on unmount', async () => {
		// Create a promise that we can check for abort signal
		let capturedSignal: AbortSignal | null = null;
		mockFetchApi.mockImplementation((_endpoint: string, options?: RequestInit) => {
			capturedSignal = options?.signal ?? null;
			// Never resolve — so component stays in loading state
			return new Promise(() => {});
		});

		const { unmount } = render(<TraceDetailPanel {...defaultProps} />);

		// Verify fetchApi was called with an AbortSignal
		expect(mockFetchApi).toHaveBeenCalledWith(
			expect.stringContaining('/v1/traces/'),
			expect.objectContaining({
				method: 'GET',
				headers: { 'X-Tenant-ID': 'default' },
			}),
		);

		// Capture the signal from the call
		const callOptions = mockFetchApi.mock.calls[0][1];
		expect(callOptions?.signal).toBeTruthy();
		expect(callOptions?.signal?.aborted).toBe(false);

		// Unmount — this should trigger abort
		unmount();

		// After unmount, the signal should be aborted
		expect(callOptions?.signal?.aborted).toBe(true);
	});

	it('calls fetchApi with correct trace ID and tenant ID', async () => {
		mockFetchApi.mockResolvedValue(validTraceResponse);

		render(<TraceDetailPanel traceId="custom-trace" tenantId="tenant-x" onClose={onClose} />);

		await waitFor(() => {
			expect(screen.getByText('What is the meaning of life?')).toBeTruthy();
		});

		expect(mockFetchApi).toHaveBeenCalledWith(
			'/v1/traces/custom-trace',
			expect.objectContaining({
				method: 'GET',
				headers: { 'X-Tenant-ID': 'tenant-x' },
			}),
		);
	});

	it('renders steps with status badges', async () => {
		mockFetchApi.mockResolvedValue({
			api_version: '1.0',
			trace: {
				trace_id: 'trace-001',
				tenant_id: 'default',
				query: 'test',
				steps: [
					{ name: 'step-ok', duration_ms: 10, status: 'success' },
					{ name: 'step-err', duration_ms: 20, status: 'error' },
					{ name: 'step-deg', duration_ms: 30, status: 'degraded' },
				],
				metadata: {},
				created_at: null,
			},
		});

		render(<TraceDetailPanel {...defaultProps} />);

		await waitFor(() => {
			// Each step's status should appear in a badge
			expect(screen.getByText('success')).toBeTruthy();
			expect(screen.getByText('error')).toBeTruthy();
			expect(screen.getByText('degraded')).toBeTruthy();
		});
	});

	it('handles overlay click to close (click on modal-overlay)', async () => {
		mockFetchApi.mockResolvedValue(validTraceResponse);

		render(<TraceDetailPanel {...defaultProps} />);

		await waitFor(() => {
			expect(screen.getByText('What is the meaning of life?')).toBeTruthy();
		});

		// Click the overlay (outside the modal content)
		const overlay = document.querySelector('.modal-overlay');
		expect(overlay).toBeTruthy();
		if (overlay) {
			fireEvent.click(overlay);
			expect(onClose).toHaveBeenCalledTimes(1);
		}
	});
});
