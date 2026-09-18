import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import { useOperationalStatus } from '../hooks/useApi';
import { BidirectionalChat } from './BidirectionalChat';

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(),
}));

vi.mock('../hooks/useApi', () => ({
    useOperationalStatus: vi.fn(),
}));

vi.mock('./WorkforcePanel', () => ({
    WorkforcePanel: () => <div data-testid="workforce-panel" />,
}));
vi.mock('./AdversarialPanel', () => ({
    AdversarialPanel: () => <div data-testid="adversarial-panel" />,
}));
vi.mock('./AutonomousLoopPanel', () => ({
    AutonomousLoopPanel: () => <div data-testid="autonomous-loop-panel" />,
}));

const mockUseTenant = vi.mocked(useTenant);
const mockUseOperationalStatus = vi.mocked(useOperationalStatus);


function headerValue(headers: HeadersInit | undefined, name: string): string | null {
    if (!headers) return null;
    return new Headers(headers).get(name);
}

function deferred<T>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((innerResolve) => {
        resolve = innerResolve;
    });
    return { promise, resolve };
}

function sseResponse(events: string[]): Response {
    const body = new ReadableStream({
        start(controller) {
            const encoder = new TextEncoder();
            controller.enqueue(encoder.encode(events.join('\n\n')));
            controller.close();
        },
    });
    return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

function renderChat() {
    return render(<BidirectionalChat />);
}

beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
    mockUseOperationalStatus.mockReturnValue({
        loading: false,
        error: null,
        getDualPlatformPlatforms: vi.fn().mockResolvedValue({ enabled: true, platforms: ['local'] }),
        runDualPlatform: vi.fn().mockResolvedValue(null),
    } as unknown as ReturnType<typeof useOperationalStatus>);
});

afterEach(() => {
    cleanup();
    vi.clearAllMocks();
    vi.unstubAllGlobals();
});

describe('BidirectionalChat tenant races', () => {

    it('replaces provisional content with an empty authoritative complete answer', async () => {
        const encoder = new TextEncoder();
        let streamController!: ReadableStreamDefaultController<Uint8Array>;
        vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(new ReadableStream<Uint8Array>({
            start(controller) {
                streamController = controller;
                controller.enqueue(encoder.encode('event: token\ndata: {"token":"unsafe provisional"}\n\n'));
            },
        }), { status: 200, headers: { 'Content-Type': 'text/event-stream' } })));

        renderChat();
        fireEvent.change(screen.getByPlaceholderText('Ask the Default agent...'), { target: { value: 'verify empty' } });
        fireEvent.click(screen.getByRole('button', { name: /send/i }));

        await waitFor(() => expect(screen.getByText('unsafe provisional')).toBeTruthy());
        await act(async () => {
            streamController.enqueue(encoder.encode('event: complete\ndata: {"answer":"","stream_metadata":{"replace_provisional":true}}\n\n'));
            streamController.close();
        });

        await waitFor(() => expect(screen.queryByText('unsafe provisional')).toBeNull());
        expect(screen.getByText('verify empty')).toBeTruthy();
        expect(screen.queryByText(/Partial response was preserved/)).toBeNull();
    });

    it('discards provisional content on a flagged stream error', async () => {
        vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse([
            'event: token\ndata: {"token":"unsafe partial"}',
            'event: error\ndata: {"reason":"verification_failed","discard_partial":true}',
        ])));

        renderChat();
        fireEvent.change(screen.getByPlaceholderText('Ask the Default agent...'), { target: { value: 'discard flagged partial' } });
        fireEvent.click(screen.getByRole('button', { name: /send/i }));

        await waitFor(() => expect(screen.getByText('verification_failed')).toBeTruthy());
        expect(screen.queryByText('unsafe partial')).toBeNull();
        expect(screen.queryByText(/Partial response was preserved/)).toBeNull();
    });

    it('clears tenant A messages and resets to a tenant B thread id on tenant switch', async () => {
        const tenantAStream = deferred<Response>();
        const tenantBStream = deferred<Response>();
        const fetchMock = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
            const tenant = headerValue(init?.headers, 'X-Tenant-ID');
            return tenant === 'tenant-b' ? tenantBStream.promise : tenantAStream.promise;
        });
        vi.stubGlobal('fetch', fetchMock);

        const { rerender } = renderChat();
        fireEvent.change(screen.getByPlaceholderText('Ask the Default agent...'), { target: { value: 'tenant a question' } });
        fireEvent.click(screen.getByRole('button', { name: /send/i }));
        expect(screen.getByText('tenant a question')).toBeTruthy();
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<BidirectionalChat />);

        expect(screen.queryByText('tenant a question')).toBeNull();
        const threadInput = screen.getByLabelText('Thread replay ID') as HTMLInputElement;
        expect(threadInput.value).toBe('chat-dashboard-thread:tenant-b');

        fireEvent.change(screen.getByPlaceholderText('Ask the Default agent...'), { target: { value: 'tenant b question' } });
        fireEvent.click(screen.getByRole('button', { name: /send/i }));
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));

        const secondUrl = String(fetchMock.mock.calls[1]?.[0]);
        expect(secondUrl).toContain('thread_id=chat-dashboard-thread%3Atenant-b');
        expect(headerValue(fetchMock.mock.calls[1]?.[1]?.headers, 'X-Tenant-ID')).toBe('tenant-b');
    });

    it('does not render a late tenant A stream response after tenant B is selected', async () => {
        const tenantAStream = deferred<Response>();
        const fetchMock = vi.fn(() => tenantAStream.promise);
        vi.stubGlobal('fetch', fetchMock);

        const { rerender } = renderChat();
        fireEvent.change(screen.getByPlaceholderText('Ask the Default agent...'), { target: { value: 'tenant a question' } });
        fireEvent.click(screen.getByRole('button', { name: /send/i }));
        await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<BidirectionalChat />);

        await act(async () => {
            tenantAStream.resolve(sseResponse([
                'event: metadata\ndata: {"thread_id":"tenant-a-thread","checkpoint_backend":"postgres"}',
                'event: complete\ndata: {"answer":"tenant a answer","thread_id":"tenant-a-thread"}',
            ]));
            await tenantAStream.promise;
        });

        expect(screen.queryByText('tenant a answer')).toBeNull();
        expect(screen.queryByText('tenant a question')).toBeNull();
        expect(screen.getByText(/Backend: not reported/)).toBeTruthy();
    });
});
