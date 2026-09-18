import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useAuth } from '../context/AuthContext';
import { useTenant } from '../context/useTenant';
import { GraphWriteQueuePanel } from './GraphWriteQueuePanel';

vi.mock('../context/AuthContext', () => ({
    useAuth: vi.fn(),
}));

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(),
}));

const mockUseAuth = vi.mocked(useAuth);
const mockUseTenant = vi.mocked(useTenant);

function okJson(body: unknown, init: ResponseInit = {}): Response {
    return new Response(JSON.stringify(body), {
        status: init.status ?? 200,
        headers: { 'Content-Type': 'application/json', ...(init.headers ?? {}) },
    });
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

function queuePayload(tenantId: string, entries: Array<Record<string, unknown>> = []) {
    return {
        api_version: 'v1',
        operation: 'graph_write_queue_status',
        tenant_id: tenantId,
        subject_id: 'user-a',
        status: entries.some((entry) => entry.status === 'failed') ? 'error' : entries.length > 0 ? 'active' : 'empty',
        queue: {
            enabled: true,
            pending_count: entries.filter((entry) => entry.status === 'pending').length,
            running_count: entries.filter((entry) => entry.status === 'running').length,
            completed_count: entries.filter((entry) => entry.status === 'completed').length,
            failed_count: entries.filter((entry) => entry.status === 'failed').length,
            total_count: entries.length,
            count_scope: 'latest_distinct_operations',
            limit: 100,
            truncated: false,
            entries,
        },
    };
}

function headerValue(init: RequestInit | undefined, name: string): string | null {
    return new Headers(init?.headers).get(name);
}

beforeEach(() => {
    mockUseTenant.mockReturnValue({
        tenantId: 'tenant-a',
        isReady: true,
    } as ReturnType<typeof useTenant>);
    mockUseAuth.mockReturnValue({
        tenants: [{ id: 'tenant-a', display_name: 'Tenant A', role: 'member' }],
    } as ReturnType<typeof useAuth>);
});

afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
});

describe('GraphWriteQueuePanel', () => {
    it('keeps legacy audit operations read-only when the durable queue is disabled', async () => {
        const payload = queuePayload('tenant-a', [
            { operation_id: 'legacy-pending', status: 'pending' },
            { operation_id: 'legacy-failed', status: 'failed' },
        ]);
        payload.queue.enabled = false;
        const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(okJson(payload));
        render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('legacy-failed')).toBeTruthy();
        expect(screen.getByRole('button', { name: 'Recover pending' }).hasAttribute('disabled')).toBe(true);
        for (const button of screen.getAllByRole('button', { name: 'Retry failed' })) {
            expect(button.hasAttribute('disabled')).toBe(true);
            fireEvent.click(button);
        }
        fireEvent.click(screen.getByRole('button', { name: 'Recover pending' }));
        expect(fetchMock).toHaveBeenCalledTimes(1);
        expect(screen.getByRole('button', { name: 'Refresh' }).hasAttribute('disabled')).toBe(false);
    });

    it('loads durable queue status for the selected tenant with credentials and tenant headers', async () => {
        const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(okJson(queuePayload('tenant-a')));

        render(<GraphWriteQueuePanel />);

        expect(await screen.findByText('Graph Write Queue')).toBeTruthy();
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
        expect(String(fetchMock.mock.calls[0][0])).toBe('/v1/graph/write-queue');
        expect(fetchMock.mock.calls[0][1]?.credentials).toBe('include');
        expect(headerValue(fetchMock.mock.calls[0][1], 'X-Tenant-ID')).toBe('tenant-a');
        expect(screen.getByText('Durable queue enabled')).toBeTruthy();
        expect(screen.getByText('0 pending · 0 running · 0 completed · 0 failed')).toBeTruthy();
    });

    it('ignores a stale tenant A response after the selected tenant changes to B', async () => {
        const tenantA = deferred<Response>();
        const tenantB = deferred<Response>();
        vi.spyOn(globalThis, 'fetch').mockImplementation((_url, options) => {
            const tenantId = headerValue(options, 'X-Tenant-ID');
            return tenantId === 'tenant-b' ? tenantB.promise : tenantA.promise;
        });

        const { rerender } = render(<GraphWriteQueuePanel />);
        await waitFor(() => expect(globalThis.fetch).toHaveBeenCalledTimes(1));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b', isReady: true } as ReturnType<typeof useTenant>);
        mockUseAuth.mockReturnValue({
            tenants: [{ id: 'tenant-b', display_name: 'Tenant B', role: 'member' }],
        } as ReturnType<typeof useAuth>);
        rerender(<GraphWriteQueuePanel />);
        await waitFor(() => expect(globalThis.fetch).toHaveBeenCalledTimes(2));

        await act(async () => {
            tenantB.resolve(okJson(queuePayload('tenant-b', [{
                operation_id: 'op-b',
                operation_type: 'upsert_relation',
                status: 'failed',
                attempts: 2,
                error: 'safe failure summary',
            }])));
            await tenantB.promise;
        });
        expect(await screen.findByText('op-b')).toBeTruthy();

        await act(async () => {
            tenantA.resolve(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-a',
                operation_type: 'upsert_entity',
                status: 'pending',
                attempts: 0,
            }])));
            await tenantA.promise;
        });

        expect(screen.getByText('op-b')).toBeTruthy();
        expect(screen.queryByText('op-a')).toBeNull();
    });

    it('posts recover and retry actions without automatic retrying writes', async () => {
        const fetchMock = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-failed',
                operation_type: 'upsert_relation',
                status: 'failed',
                attempts: 3,
                error: 'relation conflict',
            }, {
                operation_id: 'op-pending',
                operation_type: 'upsert_entity',
                status: 'pending',
                attempts: 0,
            }])))
            .mockResolvedValueOnce(okJson({ operation_id: 'op-failed', status: 'pass' }))
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-pending',
                operation_type: 'upsert_entity',
                status: 'pending',
                attempts: 0,
            }])))
            .mockResolvedValueOnce(okJson({ recovered_count: 1, status: 'pass' }))
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a')));

        render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-failed')).toBeTruthy();

        const retryButtons = screen.getAllByRole('button', { name: 'Retry failed' });
        fireEvent.click(retryButtons.find((button) => !button.hasAttribute('disabled')) as HTMLElement);
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
        expect(String(fetchMock.mock.calls[1][0])).toBe('/v1/graph/write-queue/retry');
        expect(fetchMock.mock.calls[1][1]?.method).toBe('POST');
        expect(fetchMock.mock.calls[1][1]?.credentials).toBe('include');
        expect(headerValue(fetchMock.mock.calls[1][1], 'X-Tenant-ID')).toBe('tenant-a');
        expect(headerValue(fetchMock.mock.calls[1][1], 'Content-Type')).toBe('application/json');
        expect(fetchMock.mock.calls[1][1]?.body).toBe(JSON.stringify({ operation_id: 'op-failed' }));

        fireEvent.click(screen.getByRole('button', { name: 'Recover pending' }));
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(5));
        expect(String(fetchMock.mock.calls[3][0])).toBe('/v1/graph/write-queue/recover');
        expect(headerValue(fetchMock.mock.calls[3][1], 'Content-Type')).toBe('application/json');
        expect(fetchMock.mock.calls[3][1]?.body).toBe(JSON.stringify({ limit: 10 }));
    });



    it('clears tenant A rows immediately while tenant B queue is still loading', async () => {
        const fetchMock = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-a-loaded',
                operation_type: 'upsert_entity',
                status: 'pending',
                attempts: 0,
            }])))
            .mockImplementationOnce(() => new Promise<Response>(() => undefined));

        const { rerender } = render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-a-loaded')).toBeTruthy();

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b', isReady: true } as ReturnType<typeof useTenant>);
        mockUseAuth.mockReturnValue({
            tenants: [{ id: 'tenant-b', display_name: 'Tenant B', role: 'member' }],
        } as ReturnType<typeof useAuth>);
        rerender(<GraphWriteQueuePanel />);

        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
        expect(screen.queryByText('op-a-loaded')).toBeNull();
        expect(screen.getByText('Loading graph write queue...')).toBeTruthy();
    });

    it('resets an in-flight mutation busy state when the tenant changes', async () => {
        const retryA = deferred<Response>();
        const fetchMock = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-a-failed',
                operation_type: 'upsert_relation',
                status: 'failed',
                attempts: 1,
                error: 'retry me',
            }])))
            .mockImplementationOnce(() => retryA.promise)
            .mockResolvedValueOnce(okJson(queuePayload('tenant-b', [{
                operation_id: 'op-b-failed',
                operation_type: 'upsert_relation',
                status: 'failed',
                attempts: 2,
                error: 'tenant b retryable',
            }])));

        const { rerender } = render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-a-failed')).toBeTruthy();

        fireEvent.click(screen.getByRole('button', { name: 'Retry failed' }));
        await waitFor(() => expect(screen.getByRole('button', { name: 'Retrying...' })).toBeTruthy());

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b', isReady: true } as ReturnType<typeof useTenant>);
        mockUseAuth.mockReturnValue({
            tenants: [{ id: 'tenant-b', display_name: 'Tenant B', role: 'member' }],
        } as ReturnType<typeof useAuth>);
        rerender(<GraphWriteQueuePanel />);

        expect(screen.queryByText('Retrying...')).toBeNull();
        expect(screen.queryByText('op-a-failed')).toBeNull();
        expect(await screen.findByText('op-b-failed')).toBeTruthy();
        expect(screen.getByRole('button', { name: 'Retry failed' }).hasAttribute('disabled')).toBe(false);
        expect(fetchMock).toHaveBeenCalledTimes(3);
    });

    it('rejects decimal recovery limits instead of truncating them', async () => {
        const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(okJson(queuePayload('tenant-a', [{
            operation_id: 'op-pending-decimal',
            operation_type: 'upsert_entity',
            status: 'pending',
            attempts: 0,
        }])));

        render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-pending-decimal')).toBeTruthy();

        fireEvent.change(screen.getByLabelText('Recovery limit'), { target: { value: '1.5' } });
        fireEvent.click(screen.getByRole('button', { name: 'Recover pending' }));

        expect(screen.getByText('Recovery limit must be a whole number between 1 and 100.')).toBeTruthy();
        expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('surfaces 200 error-status recovery responses with failed counts after refresh', async () => {
        const fetchMock = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-pending-error-status',
                operation_type: 'upsert_entity',
                status: 'pending',
                attempts: 0,
            }])))
            .mockResolvedValueOnce(okJson({ status: 'error', recovered_count: 0, failed_count: 2 }))
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-still-failed',
                operation_type: 'upsert_entity',
                status: 'failed',
                attempts: 1,
                error: 'still failed',
            }, {
                operation_id: 'op-second-failed',
                operation_type: 'upsert_relation',
                status: 'failed',
                attempts: 1,
                error: 'also failed',
            }])));

        render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-pending-error-status')).toBeTruthy();

        fireEvent.click(screen.getByRole('button', { name: 'Recover pending' }));

        expect((await screen.findByRole('alert')).textContent).toContain('Recovery finished with 2 failed operations.');
        expect(screen.getByText('0 pending · 0 running · 0 completed · 2 failed')).toBeTruthy();
        expect(screen.getByText('op-still-failed')).toBeTruthy();
        expect(fetchMock).toHaveBeenCalledTimes(3);
    });

    it('disables write actions for read-only tenant roles while leaving refresh available', async () => {
        mockUseAuth.mockReturnValue({
            tenants: [{ id: 'tenant-a', display_name: 'Tenant A', role: 'viewer' }],
        } as ReturnType<typeof useAuth>);
        vi.spyOn(globalThis, 'fetch').mockResolvedValue(okJson(queuePayload('tenant-a', [{
            operation_id: 'op-failed',
            operation_type: 'upsert_relation',
            status: 'failed',
            attempts: 1,
            error: 'blocked',
        }, {
            operation_id: 'op-pending',
            operation_type: 'upsert_entity',
            status: 'pending',
            attempts: 0,
        }])));

        render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-failed')).toBeTruthy();

        expect(screen.getByRole('button', { name: 'Refresh' }).hasAttribute('disabled')).toBe(false);
        expect(screen.getByRole('button', { name: 'Recover pending' }).hasAttribute('disabled')).toBe(true);
        for (const button of screen.getAllByRole('button', { name: 'Retry failed' })) {
            expect(button.hasAttribute('disabled')).toBe(true);
        }
    });

    it('shows gate and storage errors without retrying writes automatically', async () => {
        const fetchMock = vi.spyOn(globalThis, 'fetch')
            .mockResolvedValueOnce(okJson(queuePayload('tenant-a', [{
                operation_id: 'op-pending',
                operation_type: 'upsert_entity',
                status: 'pending',
                attempts: 0,
            }])))
            .mockResolvedValueOnce(okJson({ detail: 'Graph write queue storage is unavailable.' }, { status: 503 }));

        render(<GraphWriteQueuePanel />);
        expect(await screen.findByText('op-pending')).toBeTruthy();

        fireEvent.click(screen.getByRole('button', { name: 'Recover pending' }));

        expect((await screen.findByRole('alert')).textContent).toContain('Graph write queue storage is unavailable.');
        expect(fetchMock).toHaveBeenCalledTimes(2);
    });

    it('renders legacy disabled status distinctly and does not dump raw payload content', async () => {
        vi.spyOn(globalThis, 'fetch').mockResolvedValue(okJson({
            ...queuePayload('tenant-a', [{
                operation_id: 'op-secret',
                operation_type: 'upsert_entity',
                status: 'failed',
                attempts: 1,
                error: 'x'.repeat(200),
                payload: { document_text: 'do not render this raw source text' },
            }]),
            queue: {
                ...queuePayload('tenant-a').queue,
                enabled: false,
                failed_count: 1,
                entries: [{
                    operation_id: 'op-secret',
                    operation_type: 'upsert_entity',
                    status: 'failed',
                    attempts: 1,
                    error: 'x'.repeat(200),
                    payload: { document_text: 'do not render this raw source text' },
                }],
            },
        }));

        render(<GraphWriteQueuePanel />);

        expect(await screen.findByText('Legacy audit status / durable queue disabled')).toBeTruthy();
        expect(screen.getByText(/x{20,}/)).toBeTruthy();
        expect(screen.getByText(/\.\.\.$/)).toBeTruthy();
        expect(screen.queryByText('do not render this raw source text')).toBeNull();
    });
});
