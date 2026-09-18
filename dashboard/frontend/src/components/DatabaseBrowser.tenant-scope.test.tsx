import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import type { DatabaseStats, Document, DocumentDetails, Entity } from '../hooks/useApi';
import { DatabaseBrowser } from './DatabaseBrowser';

vi.mock('../context/useTenant', () => ({ useTenant: vi.fn() }));

type Deferred<T> = { promise: Promise<T>; resolve: (value: T) => void };

function deferred<T>(): Deferred<T> {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>(fulfill => { resolve = fulfill; });
    return { promise, resolve };
}

function selectScope(tenantId: string, subjectId = 'subject-a') {
    vi.mocked(useTenant).mockReturnValue({ tenantId, subjectId } as ReturnType<typeof useTenant>);
}

function jsonResponse(value: unknown, status = 200): Response {
    return new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } });
}

const stats: DatabaseStats = {
    documents: 1,
    parent_chunks: 1,
    child_chunks: 1,
    entities: 1,
    relations: 0,
    candidate_facts: 0,
};

function document(id: string, tenantId: string, fileName: string): Document {
    return {
        id,
        tenant_id: tenantId,
        file_name: fileName,
        collection: 'general',
        title: fileName,
        status: 'completed',
        chunk_count: 1,
        created_at: '2026-09-15T00:00:00Z',
        has_file: true,
        download_url: `/api/documents/${id}/download`,
    };
}

function details(doc: Document, chunkText: string): DocumentDetails {
    return {
        document: {
            id: doc.id,
            tenant_id: doc.tenant_id,
            file_name: doc.file_name,
            collection: doc.collection,
            title: doc.title,
            status: doc.status,
            created_at: doc.created_at,
        },
        parent_chunks: [],
        child_chunks: [{ id: `${doc.id}-chunk`, index: 0, text: chunkText, token_count: 3 }],
        entities: [],
        relations: [],
        stats: { parent_chunks: 0, child_chunks: 1, entities: 0, relations: 0 },
    };
}

function entity(id: string, name: string): Entity {
    return { id, name, entity_type: 'PERSON', mention_count: 1 };
}

function delayedBlobResponse(blob: Deferred<Blob>): Response {
    const response = new Response(null, { status: 200 });
    Object.defineProperty(response, 'blob', { value: vi.fn(() => blob.promise) });
    return response;
}

const routeHolds = new Map<string, Deferred<Response>>();
const routes = new Map<string, Response | (() => Response | Promise<Response>)>();
const requests: Array<{ method: string; path: string; tenant: string | null; subject: string | null; credentials?: RequestCredentials; body?: BodyInit | null }> = [];

function routeKey(tenant: string | null, method: string, path: string): string {
    return `${tenant ?? ''}:${method.toUpperCase()}:${path}`;
}

function hold(tenant: string, method: string, path: string): Deferred<Response> {
    const response = deferred<Response>();
    routeHolds.set(routeKey(tenant, method, path), response);
    return response;
}

function setRoute(tenant: string, method: string, path: string, response: Response | (() => Response | Promise<Response>)): void {
    routes.set(routeKey(tenant, method, path), response);
}

async function flush(): Promise<void> {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
    });
}

function installFetchMock(): void {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
        const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
        const path = new URL(raw, 'http://localhost').pathname;
        const method = (options?.method ?? 'GET').toUpperCase();
        const headers = new Headers(options?.headers);
        const tenant = headers.get('X-Tenant-ID');
        const subject = headers.get('X-Subject-ID');
        requests.push({ method, path, tenant, subject, credentials: options?.credentials, body: options?.body ?? null });
        const key = routeKey(tenant, method, path);
        const held = routeHolds.get(key);
        if (held) return held.promise;
        const routed = routes.get(key);
        if (typeof routed === 'function') return await routed();
        if (routed) return routed;
        if (method === 'GET' && path === '/api/database/stats') return jsonResponse(stats);
        if (method === 'GET' && path === '/api/database/documents') return jsonResponse({ documents: [] });
        if (method === 'GET' && path === '/api/database/entities') return jsonResponse({ entities: [] });
        throw new Error(`Unexpected request ${method} ${tenant ?? ''} ${path}`);
    }));
}

beforeEach(() => {
    selectScope('tenant-a');
    routeHolds.clear();
    routes.clear();
    requests.length = 0;
    vi.stubGlobal('confirm', vi.fn(() => true));
    vi.stubGlobal('alert', vi.fn());
    Object.defineProperty(window.URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:download') });
    Object.defineProperty(window.URL, 'revokeObjectURL', { configurable: true, value: vi.fn() });
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
    installFetchMock();
});

afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
});

describe('DatabaseBrowser tenant and subject scope isolation', () => {
    it('shows tenant B documents and ignores a late tenant A document list', async () => {
        const tenantAList = hold('tenant-a', 'GET', '/api/database/documents');
        setRoute('tenant-b', 'GET', '/api/database/documents', jsonResponse({ documents: [document('doc-b', 'tenant-b', 'tenant-b-visible.txt')] }));

        const { rerender } = render(<DatabaseBrowser />);
        await flush();

        selectScope('tenant-b');
        rerender(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-b-visible\.txt/)).toBeTruthy();

        await act(async () => {
            tenantAList.resolve(jsonResponse({ documents: [document('doc-a', 'tenant-a', 'tenant-a-secret.txt')] }));
        });
        await flush();

        expect(screen.queryByText('tenant-a-secret.txt')).toBeNull();
        expect(screen.getByText(/tenant-b-visible\.txt/)).toBeTruthy();
    });

    it('clears pending document details on tenant change and ignores the late old detail response', async () => {
        const docA = document('doc-a', 'tenant-a', 'tenant-a-doc.txt');
        setRoute('tenant-a', 'GET', '/api/database/documents', jsonResponse({ documents: [docA] }));
        setRoute('tenant-b', 'GET', '/api/database/documents', jsonResponse({ documents: [document('doc-b', 'tenant-b', 'tenant-b-doc.txt')] }));
        const detailA = hold('tenant-a', 'GET', '/api/database/documents/doc-a/details');

        const { rerender } = render(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-a-doc\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByText(/tenant-a-doc.txt/));
        expect(await screen.findByText('Loading document details...')).toBeTruthy();

        selectScope('tenant-b');
        rerender(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-b-doc\.txt/)).toBeTruthy();
        expect(screen.queryByText('Loading document details...')).toBeNull();

        await act(async () => {
            detailA.resolve(jsonResponse(details(docA, 'tenant A private chunk')));
        });
        await flush();

        expect(screen.queryByText('tenant A private chunk')).toBeNull();
        expect(screen.queryByText('tenant-a-doc.txt')).toBeNull();
    });

    it('drops selected document action IDs before a new tenant listing completes', async () => {
        const docA = document('doc-a', 'tenant-a', 'tenant-a-selected.txt');
        setRoute('tenant-a', 'GET', '/api/database/documents', jsonResponse({ documents: [docA] }));
        hold('tenant-b', 'GET', '/api/database/documents');
        setRoute('tenant-b', 'DELETE', '/api/database/documents/doc-a', jsonResponse({ status: 'deleted' }));

        const { rerender } = render(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-a-selected\.txt/)).toBeTruthy();
        const checkbox = screen.getAllByRole('checkbox')[1];
        fireEvent.click(checkbox);
        expect(screen.getByText('🗑 Delete 1 selected')).toBeTruthy();

        selectScope('tenant-b');
        rerender(<DatabaseBrowser />);
        await flush();

        expect(screen.queryByText('🗑 Delete 1 selected')).toBeNull();
        expect(screen.queryByText('tenant-a-selected.txt')).toBeNull();
        expect(requests.some(request => request.method === 'DELETE' && request.path === '/api/database/documents/doc-a')).toBe(false);
    });


    it('clears transient details on subject change while reloading shared tenant documents', async () => {
        const docA = document('doc-a', 'tenant-a', 'tenant-shared-doc.txt');
        setRoute('tenant-a', 'GET', '/api/database/documents', () => jsonResponse({ documents: [docA] }));
        const detailA = hold('tenant-a', 'GET', '/api/database/documents/doc-a/details');

        const { rerender } = render(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-shared-doc\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByText(/tenant-shared-doc\.txt/));
        expect(await screen.findByText('Loading document details...')).toBeTruthy();

        selectScope('tenant-a', 'subject-b');
        rerender(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-shared-doc\.txt/)).toBeTruthy();
        expect(screen.queryByText('Loading document details...')).toBeNull();

        await act(async () => {
            detailA.resolve(jsonResponse(details(docA, 'subject A transient detail')));
        });
        await flush();

        expect(screen.queryByText('subject A transient detail')).toBeNull();
        expect(requests.some(request => request.tenant === 'tenant-a' && request.credentials === 'include')).toBe(true);
    });

    it('suppresses a stale download failure alert after switching tenant', async () => {
        setRoute('tenant-a', 'GET', '/api/database/documents', jsonResponse({ documents: [document('doc-a', 'tenant-a', 'tenant-a-download.txt')] }));
        setRoute('tenant-b', 'GET', '/api/database/documents', jsonResponse({ documents: [document('doc-b', 'tenant-b', 'tenant-b-download.txt')] }));
        const downloadA = hold('tenant-a', 'GET', '/api/documents/doc-a/download');

        const { rerender } = render(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-a-download\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByTitle('Download original file'));

        selectScope('tenant-b');
        rerender(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-b-download\.txt/)).toBeTruthy();

        await act(async () => {
            downloadA.resolve(jsonResponse({ error: 'unavailable' }, 404));
        });
        await flush();

        expect(vi.mocked(alert)).not.toHaveBeenCalled();
        expect(requests.some(request => request.path === '/api/documents/doc-a/download' && request.tenant === 'tenant-a' && request.credentials === 'include')).toBe(true);
    });


    it('does not click a late successful download after subject remount', async () => {
        const blob = deferred<Blob>();
        setRoute('tenant-a', 'GET', '/api/database/documents', () => jsonResponse({ documents: [document('doc-a', 'tenant-a', 'tenant-a-success-download.txt')] }));
        setRoute('tenant-a', 'GET', '/api/documents/doc-a/download', delayedBlobResponse(blob));

        const { rerender } = render(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-a-success-download\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByTitle('Download original file'));
        await flush();
        const downloadRequest = requests.find(request => request.path === '/api/documents/doc-a/download');
        expect(downloadRequest?.credentials).toBe('include');

        selectScope('tenant-a', 'subject-b');
        rerender(<DatabaseBrowser />);
        await flush();

        await act(async () => {
            blob.resolve(new Blob(['late success'], { type: 'text/plain' }));
        });
        await flush();

        expect(window.URL.createObjectURL).not.toHaveBeenCalled();
        expect(HTMLAnchorElement.prototype.click).not.toHaveBeenCalled();
        expect(vi.mocked(alert)).not.toHaveBeenCalled();
    });

    it('stops a bulk delete loop before issuing the next document delete after tenant switch', async () => {
        const firstDelete = hold('tenant-a', 'DELETE', '/api/database/documents/doc-a1');
        setRoute('tenant-a', 'GET', '/api/database/documents', jsonResponse({
            documents: [
                document('doc-a1', 'tenant-a', 'tenant-a-one.txt'),
                document('doc-a2', 'tenant-a', 'tenant-a-two.txt'),
            ],
        }));
        setRoute('tenant-b', 'GET', '/api/database/documents', jsonResponse({ documents: [document('doc-b', 'tenant-b', 'tenant-b-after-delete.txt')] }));

        const { rerender } = render(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-a-one\.txt/)).toBeTruthy();
        expect(await screen.findByText(/tenant-a-two\.txt/)).toBeTruthy();
        const checkboxes = screen.getAllByRole('checkbox');
        fireEvent.click(checkboxes[1]);
        fireEvent.click(checkboxes[2]);
        fireEvent.click(screen.getByText('🗑 Delete 2 selected'));
        await flush();
        expect(requests.filter(request => request.method === 'DELETE')).toHaveLength(1);

        selectScope('tenant-b');
        rerender(<DatabaseBrowser />);
        expect(await screen.findByText(/tenant-b-after-delete\.txt/)).toBeTruthy();

        await act(async () => {
            firstDelete.resolve(jsonResponse({ status: 'deleted' }));
        });
        await flush();

        expect(requests.filter(request => request.method === 'DELETE').map(request => request.path)).toEqual(['/api/database/documents/doc-a1']);
        expect(screen.queryByText(/tenant-a-two\.txt/)).toBeNull();
    });

    it('keeps the latest same-scope document details when earlier details resolve late', async () => {
        const docA = document('doc-a', 'tenant-a', 'same-tenant-a.txt');
        const docB = document('doc-b', 'tenant-a', 'same-tenant-b.txt');
        setRoute('tenant-a', 'GET', '/api/database/documents', jsonResponse({ documents: [docA, docB] }));
        const detailA = hold('tenant-a', 'GET', '/api/database/documents/doc-a/details');
        const detailB = hold('tenant-a', 'GET', '/api/database/documents/doc-b/details');

        render(<DatabaseBrowser />);
        expect(await screen.findByText(/same-tenant-a\.txt/)).toBeTruthy();
        expect(await screen.findByText(/same-tenant-b\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByText(/same-tenant-a\.txt/));
        await flush();
        fireEvent.click(screen.getByText(/same-tenant-b\.txt/));
        await flush();

        await act(async () => {
            detailB.resolve(jsonResponse(details(docB, 'current B details')));
        });
        await flush();
        expect(screen.getByText('current B details')).toBeTruthy();

        await act(async () => {
            detailA.resolve(jsonResponse(details(docA, 'stale A details')));
        });
        await flush();

        expect(screen.queryByText('stale A details')).toBeNull();
        expect(screen.getByText('current B details')).toBeTruthy();
    });


    it('submits entity extraction for the selected document only with tenant headers', async () => {
        const docA = document('doc-a', 'tenant-a', 'extract-me.txt');
        setRoute('tenant-a', 'GET', '/api/database/documents', () => jsonResponse({ documents: [docA] }));
        setRoute('tenant-a', 'GET', '/api/database/documents/doc-a/details', jsonResponse(details(docA, 'chunk for extraction')));
        setRoute('tenant-a', 'POST', '/v1/ingestion/documents/doc-a/extract', jsonResponse({
            job_id: 'extract-job-1',
            status: 'pending',
            job: { job_id: 'extract-job-1', status: 'pending' },
        }));

        render(<DatabaseBrowser />);
        expect(await screen.findByText(/extract-me\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByText(/extract-me\.txt/));
        expect(await screen.findByText('chunk for extraction')).toBeTruthy();
        fireEvent.click(screen.getByRole('button', { name: 'Extract entities' }));

        expect(await screen.findByText(/Extraction job accepted \(pending\)/)).toBeTruthy();
        expect(screen.getByText(/Job: extract-job-1/)).toBeTruthy();
        const request = requests.find(item => item.method === 'POST' && item.path === '/v1/ingestion/documents/doc-a/extract');
        expect(request?.tenant).toBe('tenant-a');
        expect(request?.subject).toBe('subject-a');
        expect(request?.credentials).toBe('include');
        expect(JSON.parse(String(request?.body))).toEqual({ chunk_ids: [] });
        expect(requests.some(item => item.path.includes('/doc-b/extract'))).toBe(false);
    });

    it('shows extraction readiness or policy failures without processing other documents', async () => {
        const docA = document('doc-a', 'tenant-a', 'not-ready.txt');
        const docB = document('doc-b', 'tenant-a', 'other-doc.txt');
        setRoute('tenant-a', 'GET', '/api/database/documents', () => jsonResponse({ documents: [docA, docB] }));
        setRoute('tenant-a', 'GET', '/api/database/documents/doc-a/details', jsonResponse(details(docA, 'chunk for failed extraction')));
        setRoute('tenant-a', 'POST', '/v1/ingestion/documents/doc-a/extract', jsonResponse({ detail: 'entity extraction readiness failed' }, 422));

        render(<DatabaseBrowser />);
        expect(await screen.findByText(/not-ready\.txt/)).toBeTruthy();
        expect(await screen.findByText(/other-doc\.txt/)).toBeTruthy();
        fireEvent.click(screen.getByText(/not-ready\.txt/));
        expect(await screen.findByText('chunk for failed extraction')).toBeTruthy();
        fireEvent.click(screen.getByRole('button', { name: 'Extract entities' }));

        expect(await screen.findByText(/entity extraction readiness failed/)).toBeTruthy();
        expect(requests.filter(item => item.method === 'POST' && item.path.includes('/extract')).map(item => item.path)).toEqual([
            '/v1/ingestion/documents/doc-a/extract',
        ]);
    });


    it('ignores stale entity results after switching tenants', async () => {
        const tenantAEntities = hold('tenant-a', 'GET', '/api/database/entities');
        setRoute('tenant-b', 'GET', '/api/database/entities', jsonResponse({ entities: [entity('entity-b', 'Tenant B Person')] }));

        const { rerender } = render(<DatabaseBrowser />);
        fireEvent.click(screen.getByRole('button', { name: 'Entities' }));
        await flush();

        selectScope('tenant-b');
        rerender(<DatabaseBrowser />);
        fireEvent.click(screen.getByRole('button', { name: 'Entities' }));
        expect(await screen.findByText('Tenant B Person')).toBeTruthy();

        await act(async () => {
            tenantAEntities.resolve(jsonResponse({ entities: [entity('entity-a', 'Tenant A Secret Person')] }));
        });
        await flush();

        expect(screen.queryByText('Tenant A Secret Person')).toBeNull();
        expect(screen.getByText('Tenant B Person')).toBeTruthy();
    });
});
