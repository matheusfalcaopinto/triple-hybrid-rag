/**
 * Unit tests for RagStudio — focuses on the answer section with citation
 * parsing, streaming answer display, and generation status rendering.
 * Mock fetch/EventSource at the global level; avoid live API calls.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, cleanup } from '@testing-library/react';
import { RagStudio } from './RagStudio';

afterEach(cleanup);

// Mock the hooks/useApi module so useTenant is never called
vi.mock('../hooks/useApi', () => ({
	fetchApi: vi.fn(),
	useRetrieval: vi.fn(() => ({
		data: null,
		loading: false,
		error: null,
		query: vi.fn(),
	})),
}));

// Mock the tenant context
vi.mock('../context/useTenant', () => ({
	useTenant: vi.fn(() => ({ tenantId: 'default' })),
}));

// Mock window.EventSource
class MockEventSource {
	url: string;
	_listeners: Map<string, Array<(event: MessageEvent) => void>> = new Map();
	_wasClosed: boolean = false;
	readonly CONNECTING: number = 0;
	readonly OPEN: number = 1;
	readonly CLOSED: number = 2;
	readyState: number = 0;

	constructor(url: string) {
		this.url = url;
	}

	addEventListener(type: string, listener: (event: MessageEvent) => void): void {
		if (!this._listeners.has(type)) {
			this._listeners.set(type, []);
		}
		this._listeners.get(type)!.push(listener);
	}

	dispatchEvent(_event: Event): boolean {
		return true;
	}

	removeEventListener(_type: string, _listener: (event: MessageEvent) => void): void {
		// no-op for mock
	}

	close(): void {
		this._wasClosed = true;
	}
}

let mockEventSourceInstance: MockEventSource | null = null;

beforeEach(() => {
	mockEventSourceInstance = null;
	vi.stubGlobal('EventSource', vi.fn((url: string) => {
		const instance = new MockEventSource(url);
		mockEventSourceInstance = instance;
		return instance as unknown as EventSource;
	}));
});

afterEach(() => {
	vi.unstubAllGlobals();
	vi.clearAllMocks();
	mockEventSourceInstance = null;
});

import { fetchApi, useRetrieval } from '../hooks/useApi';
const mockFetchApi = vi.mocked(fetchApi);
const mockUseRetrieval = vi.mocked(useRetrieval);

describe('RagStudio — answer section with citation parsing', () => {
	it('renders generated answer with citation segments as badges', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: {
				query: 'test query',
				results: [],
				total_results: 0,
				generation_status: 'generated',
				answer_status: 'generated',
				answer: 'According to source [c1] and also [c2] this is the answer.',
			},
			loading: false,
			error: null,
			query: vi.fn(),
		});

		render(<RagStudio />);

		await waitFor(() => {
			expect(screen.getByText(/According to source/)).toBeTruthy();
		});

		// Citation text is rendered via RedactedText which wraps in a <span>,
		// so the parent element has the badge classes and data-citation attr.
		const citationBadge1 = screen.getByText('[c1]');
		expect(citationBadge1).toBeTruthy();
		const parent1 = citationBadge1.parentElement;
		expect(parent1?.className).toContain('badge');
		expect(parent1?.className).toContain('badge-purple');
		expect(parent1?.getAttribute('data-citation')).toBe('[c1]');

		const citationBadge2 = screen.getByText('[c2]');
		expect(citationBadge2).toBeTruthy();
		const parent2 = citationBadge2.parentElement;
		expect(parent2?.getAttribute('data-citation')).toBe('[c2]');
	});

	it('renders answer without citations as plain text', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: {
				query: 'test',
				results: [],
				total_results: 0,
				generation_status: 'generated',
				answer_status: 'generated',
				answer: 'This is a plain answer without any citation markers.',
			},
			loading: false,
			error: null,
			query: vi.fn(),
		});

		render(<RagStudio />);

		await waitFor(() => {
			expect(screen.getByText(/plain answer without any citation/)).toBeTruthy();
		});

		expect(screen.queryByText(/\[c\d+\]/)).toBeNull();
	});

	it('shows "Generation not run" status when generation_status is not_run', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: {
				query: 'test',
				results: [],
				total_results: 0,
				generation_status: 'not_run',
				answer_status: 'retrieval_only',
			},
			loading: false,
			error: null,
			query: vi.fn(),
		});

		render(<RagStudio />);

		await waitFor(() => {
			expect(screen.getByText('Generation not run')).toBeTruthy();
		});
	});

	it('shows verification status badge when present', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: {
				query: 'test',
				results: [],
				total_results: 0,
				generation_status: 'generated',
				answer_status: 'generated',
				verification_status: 'verified',
				answer: 'Verified answer content.',
			},
			loading: false,
			error: null,
			query: vi.fn(),
		});

		render(<RagStudio />);

		await waitFor(() => {
			expect(screen.getByText('verified')).toBeTruthy();
		});
	});

	it('shows answer_provider info when present', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: {
				query: 'test',
				results: [],
				total_results: 0,
				generation_status: 'generated',
				answer_status: 'generated',
				answer: 'Generated answer.',
				answer_provider: {
					provider_name: 'OpenAI',
					model: 'gpt-4o',
				},
			},
			loading: false,
			error: null,
			query: vi.fn(),
		});

		render(<RagStudio />);

		await waitFor(() => {
			expect(screen.getByText(/Generated by/)).toBeTruthy();
			expect(screen.getByText(/OpenAI\/gpt-4o/)).toBeTruthy();
		});
	});

	it('shows initial empty state', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: null,
			loading: false,
			error: null,
			query: vi.fn(),
		});

		render(<RagStudio />);

		expect(screen.getByText('Enter a query to search your documents')).toBeTruthy();
	});

	it('shows error state when error is present', async () => {
		mockFetchApi.mockResolvedValue({ config: {} });
		mockUseRetrieval.mockReturnValue({
			data: null,
			loading: false,
			error: 'API connection failed',
			query: vi.fn(),
		});

		render(<RagStudio />);

		await waitFor(() => {
			expect(screen.getByText(/Error: API connection failed/)).toBeTruthy();
		});
	});
});
