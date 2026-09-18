import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import {
    useAgentBudget,
    useHumanReviews,
    useOrchestrationLoop,
    type HumanReviewProposal,
    type OrchestrationLoopResponse,
} from '../hooks/useApi';
import { AutonomousLoopPanel } from './AutonomousLoopPanel';

vi.mock('../context/useTenant', () => ({
    useTenant: vi.fn(),
}));

vi.mock('../hooks/useApi', () => ({
    useAgentBudget: vi.fn(),
    useHumanReviews: vi.fn(),
    useOrchestrationLoop: vi.fn(),
}));

const mockUseTenant = vi.mocked(useTenant);
const mockUseAgentBudget = vi.mocked(useAgentBudget);
const mockUseHumanReviews = vi.mocked(useHumanReviews);
const mockUseOrchestrationLoop = vi.mocked(useOrchestrationLoop);

function loopResponse(results: Record<string, unknown>[]): OrchestrationLoopResponse {
    return {
        api_version: '1',
        tenant_id: 'tenant-a',
        job: {
            job_id: 'loop-job-1',
            tenant_id: 'tenant-a',
            workflow_name: 'orchestration_loop',
            status: 'completed',
            completed_steps: ['iteration-1', 'iteration-2'],
        },
        result: {
            success: true,
            queue: [],
            results,
            status: {
                status: 'completed',
                iterations: 2,
            },
        },
        metadata: {
            checkpoint_count: 2,
            max_iterations: 2,
        },
    };
}

function pausedLoop(jobId: string): OrchestrationLoopResponse {
    const response = loopResponse([]);
    return {
        ...response,
        job: { ...response.job, job_id: jobId, status: 'failed', completed_steps: [] },
        result: { success: false, status: { status: 'human_review_required' } },
        metadata: { checkpoint_count: 1, max_iterations: 1 },
        error: 'human_review_required',
    };
}

beforeEach(() => {
    mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
    mockUseAgentBudget.mockReturnValue({
        loading: false,
        error: null,
        getCurrentBudgetSession: vi.fn().mockResolvedValue(null),
        getBudgetSession: vi.fn().mockResolvedValue(null),
        resetBudgetSession: vi.fn().mockResolvedValue(null),
    });
    mockUseHumanReviews.mockReturnValue({
        loading: false,
        error: null,
        listHumanReviews: vi.fn().mockResolvedValue([]),
        getHumanReview: vi.fn().mockResolvedValue(null),
        decideHumanReview: vi.fn().mockResolvedValue(null),
    });
});

afterEach(() => {
    cleanup();
    vi.clearAllMocks();
});

describe('AutonomousLoopPanel', () => {
    it.each(['generated', 'explicit'] as const)('recovers a persisted human-review job with a %s ID after submit fails', async (idKind) => {
        const submitLoop = vi.fn<ReturnType<typeof useOrchestrationLoop>['submitLoop']>().mockResolvedValue(null);
        const getLoopJob = vi.fn(async (jobId: string) => pausedLoop(jobId));
        mockUseOrchestrationLoop.mockReturnValue({
            loading: false,
            error: null,
            submitLoop,
            getLoopJob,
            resumeLoopJob: vi.fn().mockResolvedValue(null),
            stopLoopJob: vi.fn().mockResolvedValue(null),
        });

        render(<AutonomousLoopPanel />);
        if (idKind === 'explicit') {
            fireEvent.change(screen.getByLabelText('Loop Job ID'), { target: { value: 'existing-loop-job' } });
        }
        fireEvent.click(screen.getByLabelText('Require human review before applying loop effects'));
        fireEvent.click(screen.getByRole('button', { name: 'Submit Loop' }));

        await waitFor(() => expect(getLoopJob).toHaveBeenCalledOnce());
        const submitted = submitLoop.mock.calls[0][0];
        expect(submitted.job_id).toMatch(idKind === 'explicit' ? /^existing-loop-job$/ : /^loop-ui-/);
        expect(submitted.metadata?.require_human_review).toBe(true);
        expect(getLoopJob).toHaveBeenCalledWith(submitted.job_id, { recoverSubmission: true });
        expect(await screen.findByText(`Recovered loop job ${submitted.job_id} failed`)).toBeTruthy();
        expect(screen.getByLabelText('Loop job id').textContent).toBe(submitted.job_id);
        expect(screen.getByText('human_review_required')).toBeTruthy();
        expect(submitLoop).toHaveBeenCalledOnce();
    });

    it('keeps the generated ID without reporting recovery when the job cannot be found', async () => {
        const submitLoop = vi.fn<ReturnType<typeof useOrchestrationLoop>['submitLoop']>().mockResolvedValue(null);
        const getLoopJob = vi.fn().mockResolvedValue(null);
        mockUseOrchestrationLoop.mockReturnValue({
            loading: false,
            error: null,
            submitLoop,
            getLoopJob,
            resumeLoopJob: vi.fn().mockResolvedValue(null),
            stopLoopJob: vi.fn().mockResolvedValue(null),
        });

        render(<AutonomousLoopPanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Submit Loop' }));

        await waitFor(() => expect(getLoopJob).toHaveBeenCalledOnce());
        const submittedId = submitLoop.mock.calls[0][0].job_id;
        expect(getLoopJob).toHaveBeenCalledWith(submittedId, { recoverSubmission: true });
        expect((screen.getByLabelText('Loop Job ID') as HTMLInputElement).value).toBe(submittedId);
        expect(screen.queryByText(/Recovered loop job/)).toBeNull();
        expect(screen.queryByLabelText('Loop job id')).toBeNull();
        expect(submitLoop).toHaveBeenCalledOnce();
    });

    it('approves a recovered human review before resuming the same job', async () => {
        const review: HumanReviewProposal = {
            review_id: 'review-for-loop',
            tenant_id: 'tenant-a',
            job_id: 'existing-loop-job',
            status: 'pending',
            action: { kind: 'persist_candidate_facts' },
            action_hash: 'reviewed-action-hash',
            config_hash: 'reviewed-config-hash',
        };
        const listHumanReviews = vi.fn().mockResolvedValue([review]);
        const decideHumanReview = vi.fn().mockResolvedValue({ ...review, status: 'approved' });
        mockUseHumanReviews.mockReturnValue({
            loading: false,
            error: null,
            listHumanReviews,
            getHumanReview: vi.fn().mockResolvedValue(review),
            decideHumanReview,
        });
        const completed = loopResponse([]);
        completed.job.job_id = review.job_id!;
        const resumeLoopJob = vi.fn().mockResolvedValue(completed);
        mockUseOrchestrationLoop.mockReturnValue({
            loading: false,
            error: null,
            submitLoop: vi.fn().mockResolvedValue(null),
            getLoopJob: vi.fn(async (jobId: string) => pausedLoop(jobId)),
            resumeLoopJob,
            stopLoopJob: vi.fn().mockResolvedValue(null),
        });

        render(<AutonomousLoopPanel />);
        fireEvent.change(screen.getByLabelText('Loop Job ID'), { target: { value: review.job_id } });
        fireEvent.click(screen.getByRole('button', { name: 'Check Loop Status' }));
        await screen.findByLabelText('Loop job id');
        fireEvent.click(screen.getByRole('button', { name: 'Load Human Reviews' }));
        await screen.findByLabelText('Human review id');
        expect(listHumanReviews).toHaveBeenCalledWith({ status_filter: 'pending', job_id: review.job_id });
        expect(screen.getByLabelText('Human review action hash').textContent).toContain(review.action_hash);
        expect(resumeLoopJob).not.toHaveBeenCalled();

        fireEvent.change(screen.getByLabelText('Human Review Decision Reason'), { target: { value: 'Verified the proposed evidence.' } });
        fireEvent.click(screen.getByRole('button', { name: 'Approve Review' }));
        await waitFor(() => expect(screen.getByLabelText('Human review status').textContent).toBe('approved (ready to apply)'));
        expect(decideHumanReview).toHaveBeenCalledWith(review.review_id, {
            decision: 'approved',
            reason: 'Verified the proposed evidence.',
            expected_status: 'pending',
            idempotency_key: 'human-review-ui-review-for-loop-approved',
        });
        fireEvent.click(screen.getByRole('button', { name: 'Resume Loop' }));
        expect(await screen.findByText('Loop job existing-loop-job completed')).toBeTruthy();
        expect(resumeLoopJob).toHaveBeenCalledOnce();
        expect(resumeLoopJob).toHaveBeenCalledWith(review.job_id);
    });

    it('renders objectives from the public loop result plan shape', async () => {
        const submitLoop = vi.fn().mockResolvedValue(
            loopResponse([
                {
                    error: null,
                    extracted: [],
                    fetched: [],
                    follow_up_items: [],
                    item: {
                        objective: 'Fallback objective from item',
                    },
                    plan: {
                        objective: 'Inspect tenant corpus for unresolved evidence gaps',
                        steps: ['retrieve', 'summarize'],
                        metadata: { source: 'loop' },
                    },
                    success: true,
                    write_result: { stored: true },
                },
                {
                    output: 'Legacy flat output is still shown',
                    success: true,
                },
            ]),
        );
        mockUseOrchestrationLoop.mockReturnValue({
            loading: false,
            error: null,
            submitLoop,
            getLoopJob: vi.fn().mockResolvedValue(null),
            resumeLoopJob: vi.fn().mockResolvedValue(null),
            stopLoopJob: vi.fn().mockResolvedValue(null),
        });

        render(<AutonomousLoopPanel />);
        fireEvent.click(screen.getByRole('button', { name: 'Submit Loop' }));

        expect(await screen.findByText('Inspect tenant corpus for unresolved evidence gaps')).toBeTruthy();
        expect(screen.getByText('Legacy flat output is still shown')).toBeTruthy();
        expect(screen.queryByText('Loop iteration 1')).toBeNull();
        expect(screen.getByLabelText('Loop iterations').textContent).toBe('2/2 iteration(s)');
        expect(screen.getByText('Loop Status')).toBeTruthy();
        expect(screen.getByText('status')).toBeTruthy();
    });
});
