import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AdversarialPanel } from './AdversarialPanel';
import { WorkforcePanel } from './WorkforcePanel';
import type { AdversarialResponse, WorkforceResponse } from '../hooks/useApi';
import { useAdversarialAgent, useAgentTools, useWorkforce } from '../hooks/useApi';
import { useTenant } from '../context/useTenant';

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(),
}));

vi.mock('../hooks/useApi', () => ({
    useAdversarialAgent: vi.fn(),
    useAgentTools: vi.fn(),
    useWorkforce: vi.fn(),
}));

const mockUseTenant = vi.mocked(useTenant);
const mockUseAdversarialAgent = vi.mocked(useAdversarialAgent);
const mockUseWorkforce = vi.mocked(useWorkforce);
const mockUseAgentTools = vi.mocked(useAgentTools);

function deferred<T>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((innerResolve) => {
        resolve = innerResolve;
    });
    return { promise, resolve };
}

function adversarialResponse(tenantId: string, jobId = `${tenantId}-adversarial-job`): AdversarialResponse {
    return {
        api_version: '1',
        tenant_id: tenantId,
        job: {
            job_id: jobId,
            tenant_id: tenantId,
            workflow_name: 'adversarial',
            status: 'completed',
            completed_steps: ['present'],
        },
        result: {
            answer: `${tenantId} synthesis`,
            steps: [{ phase: 'present', content: `${tenantId} phase`, success: true }],
            counterarguments: [{ argument: `${tenantId} counterargument` }],
        },
        metadata: { checkpoint_count: 1 },
    };
}

function workforceResponse(tenantId: string, jobId = `${tenantId}-workforce-job`): WorkforceResponse {
    return {
        api_version: '1',
        tenant_id: tenantId,
        job: {
            job_id: jobId,
            tenant_id: tenantId,
            workflow_name: 'workforce',
            status: 'completed',
            completed_steps: ['task-1'],
        },
        result: {
            results: [
                {
                    task_id: 'task-1',
                    agent_id: 'agent-1',
                    task_type: 'search',
                    success: true,
                    output: `${tenantId} workforce output`,
                    tool_names: ['retrieval'],
                    metadata: {},
                },
            ],
        },
        metadata: {},
    };
}

beforeEach(() => {
    mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
    mockUseAdversarialAgent.mockReturnValue({
        loading: false,
        error: null,
        submitAdversarial: vi.fn(),
        getAdversarialJob: vi.fn(),
        resumeAdversarial: vi.fn(),
    });
    mockUseWorkforce.mockReturnValue({
        loading: false,
        error: null,
        submitWorkforce: vi.fn(),
        getWorkforceJob: vi.fn(),
        resumeWorkforce: vi.fn(),
        wasLastSubmitRecoverable: vi.fn(() => true),
    });
    mockUseAgentTools.mockReturnValue({
        loading: false,
        error: null,
        loadTools: vi.fn(),
    });
});

afterEach(() => {
    cleanup();
    vi.clearAllMocks();
});

describe('tenant scoped agent panels', () => {
    it('clears adversarial state when the active tenant changes', async () => {
        const submitAdversarial = vi.fn().mockResolvedValue(adversarialResponse('tenant-a'));
        mockUseAdversarialAgent.mockReturnValue({
            loading: false,
            error: null,
            submitAdversarial,
            getAdversarialJob: vi.fn(),
            resumeAdversarial: vi.fn(),
        });

        const { rerender } = render(<AdversarialPanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Run Adversarial Flow' }));

        expect((await screen.findByLabelText('Adversarial tenant')).textContent).toContain('tenant-a');
        expect(screen.getByText('tenant-a synthesis')).toBeTruthy();

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<AdversarialPanel />);

        expect(screen.queryByLabelText('Adversarial tenant')).toBeNull();
        expect(screen.queryByText('tenant-a synthesis')).toBeNull();
        expect(screen.queryByText('tenant-a phase')).toBeNull();
    });

    it('ignores adversarial responses that resolve after a tenant change', async () => {
        const pending = deferred<AdversarialResponse | null>();
        const submitAdversarial = vi.fn().mockReturnValue(pending.promise);
        mockUseAdversarialAgent.mockReturnValue({
            loading: false,
            error: null,
            submitAdversarial,
            getAdversarialJob: vi.fn(),
            resumeAdversarial: vi.fn(),
        });

        const { rerender } = render(<AdversarialPanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Run Adversarial Flow' }));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<AdversarialPanel />);

        await act(async () => {
            pending.resolve(adversarialResponse('tenant-a'));
            await pending.promise;
        });

        await waitFor(() => {
            expect(screen.queryByLabelText('Adversarial tenant')).toBeNull();
        });
        expect(screen.queryByText('tenant-a synthesis')).toBeNull();
    });


    it('recovers adversarial jobs by generated id when a submit response is unavailable', async () => {
        const submitAdversarial = vi.fn().mockResolvedValue(null);
        const getAdversarialJob = vi.fn(async (jobId: string) => adversarialResponse('tenant-a', jobId));
        mockUseAdversarialAgent.mockReturnValue({
            loading: false,
            error: null,
            submitAdversarial,
            getAdversarialJob,
            resumeAdversarial: vi.fn(),
        });

        render(<AdversarialPanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Run Adversarial Flow' }));

        expect(await screen.findByText('tenant-a synthesis')).toBeTruthy();
        const submittedPayload = submitAdversarial.mock.calls[0]?.[0];
        const generatedJobId = submittedPayload?.job_id;
        expect(typeof generatedJobId).toBe('string');
        expect(generatedJobId).toMatch(/^adversarial-ui-/);
        expect(getAdversarialJob).toHaveBeenCalledWith(generatedJobId);
        expect((await screen.findByLabelText('Adversarial job id')).textContent).toBe(generatedJobId);
    });

    it('clears workforce state when the active tenant changes', async () => {
        const submitWorkforce = vi.fn().mockResolvedValue(workforceResponse('tenant-a'));
        mockUseWorkforce.mockReturnValue({
            loading: false,
            error: null,
            submitWorkforce,
            getWorkforceJob: vi.fn(),
            resumeWorkforce: vi.fn(),
            wasLastSubmitRecoverable: vi.fn(() => true),
        });

        const { rerender } = render(<WorkforcePanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Submit Workforce Task' }));

        expect((await screen.findByLabelText('Workforce tenant')).textContent).toContain('tenant-a');
        expect(screen.getByText('tenant-a workforce output')).toBeTruthy();

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<WorkforcePanel />);

        expect(screen.queryByLabelText('Workforce tenant')).toBeNull();
        expect(screen.queryByText('tenant-a workforce output')).toBeNull();
    });



    it('recovers workforce jobs by generated id when a submit response is unavailable', async () => {
        const submitWorkforce = vi.fn().mockResolvedValue(null);
        const getWorkforceJob = vi.fn(async (jobId: string) => workforceResponse('tenant-a', jobId));
        mockUseWorkforce.mockReturnValue({
            loading: false,
            error: null,
            submitWorkforce,
            getWorkforceJob,
            resumeWorkforce: vi.fn(),
            wasLastSubmitRecoverable: vi.fn(() => true),
        });

        render(<WorkforcePanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Submit Workforce Task' }));

        expect(await screen.findByText('tenant-a workforce output')).toBeTruthy();
        const submittedPayload = submitWorkforce.mock.calls[0]?.[0];
        const generatedJobId = submittedPayload?.job_id;
        expect(typeof generatedJobId).toBe('string');
        expect(generatedJobId).toMatch(/^workforce-ui-/);
        expect(getWorkforceJob).toHaveBeenCalledWith(generatedJobId);
        expect((await screen.findByLabelText('Workforce job id')).textContent).toBe(generatedJobId);
    });

    it('keeps a pending workforce job current when tools load while the job is running', async () => {
        const pendingJob = deferred<WorkforceResponse | null>();
        const submitWorkforce = vi.fn().mockReturnValue(pendingJob.promise);
        const loadTools = vi.fn().mockResolvedValue({
            tenant_id: 'tenant-a',
            tools: [
                {
                    name: 'retrieval',
                    description: 'Tenant retrieval tool',
                    schema: {},
                    policy: { enabled: true, requires_confirmation: false },
                    available: true,
                },
            ],
        });
        mockUseWorkforce.mockReturnValue({
            loading: false,
            error: null,
            submitWorkforce,
            getWorkforceJob: vi.fn(),
            resumeWorkforce: vi.fn(),
            wasLastSubmitRecoverable: vi.fn(() => true),
        });
        mockUseAgentTools.mockReturnValue({
            loading: false,
            error: null,
            loadTools,
        });

        render(<WorkforcePanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Submit Workforce Task' }));
        fireEvent.click(screen.getByRole('button', { name: 'Load Available Tools' }));

        expect(await screen.findByText('Tenant retrieval tool')).toBeTruthy();

        await act(async () => {
            pendingJob.resolve(workforceResponse('tenant-a'));
            await pendingJob.promise;
        });

        expect(await screen.findByLabelText('Workforce tenant')).toBeTruthy();
        expect(screen.getByText('tenant-a workforce output')).toBeTruthy();
        expect(screen.getByText('Tenant retrieval tool')).toBeTruthy();
    });

    it('keeps a pending workforce tool load current when a job completes first', async () => {
        const pendingTools = deferred<{ tenant_id: string; tools: Array<{ name: string; description: string; schema: Record<string, unknown>; policy: { enabled: boolean; requires_confirmation: boolean }; available: boolean }> } | null>();
        const submitWorkforce = vi.fn().mockResolvedValue(workforceResponse('tenant-a'));
        const loadTools = vi.fn().mockReturnValue(pendingTools.promise);
        mockUseWorkforce.mockReturnValue({
            loading: false,
            error: null,
            submitWorkforce,
            getWorkforceJob: vi.fn(),
            resumeWorkforce: vi.fn(),
            wasLastSubmitRecoverable: vi.fn(() => true),
        });
        mockUseAgentTools.mockReturnValue({
            loading: false,
            error: null,
            loadTools,
        });

        render(<WorkforcePanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Load Available Tools' }));
        fireEvent.click(screen.getByRole('button', { name: 'Submit Workforce Task' }));

        expect(await screen.findByText('tenant-a workforce output')).toBeTruthy();

        await act(async () => {
            pendingTools.resolve({
                tenant_id: 'tenant-a',
                tools: [
                    {
                        name: 'retrieval',
                        description: 'Tenant retrieval tool',
                        schema: {},
                        policy: { enabled: true, requires_confirmation: false },
                        available: true,
                    },
                ],
            });
            await pendingTools.promise;
        });

        expect(await screen.findByText('Tenant retrieval tool')).toBeTruthy();
        expect(screen.getByText('tenant-a workforce output')).toBeTruthy();
    });

    it('ignores workforce responses that resolve after a tenant change', async () => {
        const pending = deferred<WorkforceResponse | null>();
        const submitWorkforce = vi.fn().mockReturnValue(pending.promise);
        mockUseWorkforce.mockReturnValue({
            loading: false,
            error: null,
            submitWorkforce,
            getWorkforceJob: vi.fn(),
            resumeWorkforce: vi.fn(),
            wasLastSubmitRecoverable: vi.fn(() => true),
        });

        const { rerender } = render(<WorkforcePanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Submit Workforce Task' }));

        mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
        rerender(<WorkforcePanel />);

        await act(async () => {
            pending.resolve(workforceResponse('tenant-a'));
            await pending.promise;
        });

        await waitFor(() => {
            expect(screen.queryByLabelText('Workforce tenant')).toBeNull();
        });
        expect(screen.queryByText('tenant-a workforce output')).toBeNull();
    });
});
