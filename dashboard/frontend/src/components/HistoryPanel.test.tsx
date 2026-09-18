import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import { fetchApi } from '../hooks/useApi';
import { HistoryPanel } from './HistoryPanel';

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(),
}));

vi.mock('../hooks/useApi', () => ({
    fetchApi: vi.fn(),
}));

vi.mock('./FeedbackControls', () => ({
    FeedbackControls: () => <span data-testid="feedback-controls" />,
}));

const mockUseTenant = vi.mocked(useTenant);
const mockFetchApi = vi.mocked(fetchApi);

interface HistoryEntry {
    id: string;
    query: string;
    results_count: number;
    timestamp: string;
}


function headerValue(headers: HeadersInit | undefined, name: string): string | null {
    if (!headers) return null;
    return new Headers(headers).get(name);
}

function deferred<T>() {
    let resolve!: (value: T) => void;
    let reject!: (reason?: unknown) => void;
    const promise = new Promise<T>((innerResolve, innerReject) => {
        resolve = innerResolve;
        reject = innerReject;
    });
    return { promise, resolve, reject };
}

function historyResponse(entries: HistoryEntry[]) {
    return { entries, total: entries.length };
}

function entry(id: string, query: string): HistoryEntry {
    return {
        id,
        query,
        results_count: 1,
        timestamp: '2026-09-11T12:00:00Z',
    };
}

beforeEach(() => {
    mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
});

afterEach(() => {
    cleanup();
    vi.clearAllMocks();
});

describe('HistoryPanel tenant races', () => {
    it('ignores a stale tenant history load that resolves after the selected tenant changed', async () => {
        const tenantALoad = deferred<ReturnType<typeof historyResponse>>();
        const tenantBLoad = deferred<ReturnType<typeof historyResponse>>();
        mockFetchApi.mockImplementation(async (_endpoint, options) => {
            const tenant = headerValue(options?.headers, 'X-Tenant-ID');
            return tenant === 'tenant-b' ? tenantBLoad.promise : tenantALoad.promise;
        });

        const { rerender } = render(<HistoryPanel onReplay={vi.fn()} />);
        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledTimes(1));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<HistoryPanel onReplay={vi.fn()} />);
        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledTimes(2));

        await act(async () => {
            tenantBLoad.resolve(historyResponse([entry('b-1', 'tenant b query')]));
            await tenantBLoad.promise;
        });
        expect(await screen.findByText('tenant b query')).toBeTruthy();

        await act(async () => {
            tenantALoad.resolve(historyResponse([entry('a-1', 'tenant a query')]));
            await tenantALoad.promise;
        });

        expect(screen.queryByText('tenant a query')).toBeNull();
        expect(screen.getByText('tenant b query')).toBeTruthy();
    });

    it('does not let a pending tenant A delete mutate tenant B history after a switch', async () => {
        const tenantALoad = deferred<ReturnType<typeof historyResponse>>();
        const tenantBLoad = deferred<ReturnType<typeof historyResponse>>();
        const tenantADelete = deferred<unknown>();

        mockFetchApi.mockImplementation(async (endpoint, options) => {
            const tenant = headerValue(options?.headers, 'X-Tenant-ID');
            const method = options?.method;
            if (endpoint === '/v1/history/a-1' && method === 'DELETE') {
                return tenantADelete.promise;
            }
            return tenant === 'tenant-b' ? tenantBLoad.promise : tenantALoad.promise;
        });

        const { rerender } = render(<HistoryPanel onReplay={vi.fn()} />);
        await act(async () => {
            tenantALoad.resolve(historyResponse([entry('a-1', 'shared visible query')]));
            await tenantALoad.promise;
        });
        expect(await screen.findByText('shared visible query')).toBeTruthy();

        fireEvent.click(screen.getByTitle('Delete this entry'));
        await waitFor(() => expect(mockFetchApi).toHaveBeenCalledWith('/v1/history/a-1', expect.objectContaining({ method: 'DELETE' })));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<HistoryPanel onReplay={vi.fn()} />);
        await act(async () => {
            tenantBLoad.resolve(historyResponse([entry('b-1', 'tenant b query')]));
            await tenantBLoad.promise;
        });
        expect(await screen.findByText('tenant b query')).toBeTruthy();

        await act(async () => {
            tenantADelete.resolve({});
            await tenantADelete.promise;
        });

        expect(screen.getByText('tenant b query')).toBeTruthy();
        expect(screen.queryByText('shared visible query')).toBeNull();
    });
});
