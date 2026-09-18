import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useTenant } from '../context/useTenant';
import { useOrchestrationLoop, type OrchestrationLoopResponse } from './useApi';

vi.mock('../context/useTenant', () => ({ useTenant: vi.fn() }));

const mockUseTenant = vi.mocked(useTenant);
const payload = { objectives: ['Inspect evidence'], job_id: 'loop-job-1' };

function response(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

function persistedJob(tenantId = 'tenant-a', jobId = payload.job_id): OrchestrationLoopResponse {
  return {
    api_version: '1',
    tenant_id: tenantId,
    job: {
      job_id: jobId,
      tenant_id: tenantId,
      workflow_name: 'autonomous_orchestration_loop',
      status: 'failed',
      completed_steps: [],
    },
    result: { success: false, status: { status: 'human_review_required' } },
    metadata: { checkpoint_count: 1 },
    error: 'human_review_required',
    reason: 'orchestration_execution_failed',
  };
}

beforeEach(() => {
  mockUseTenant.mockReturnValue({ tenantId: 'tenant-a' } as ReturnType<typeof useTenant>);
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('orchestration submission recovery', () => {
  it.each([
    [403, 'admin_or_owner_role_required'],
    [503, 'runtime_config_unavailable'],
    [503, 'orchestration_loop_disabled'],
    [422, 'invalid_objectives'],
  ])('preserves a definitive %s rejection without a status request (%s)', async (status, reason) => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(response({ detail: { reason } }, Number(status)))
      .mockResolvedValueOnce(response({ detail: 'Job not found' }, 404));
    const { result } = renderHook(() => useOrchestrationLoop());
    await act(async () => { await result.current.submitLoop(payload); });
    const submissionError = result.current.error;
    expect(submissionError).toContain(String(reason));
    await act(async () => {
      expect(await result.current.getLoopJob(payload.job_id, { recoverSubmission: true })).toBeNull();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result.current.error).toBe(submissionError);
    expect(result.current.loading).toBe(false);
  });

  it('retains a network failure when recovery cannot find the submitted job', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockRejectedValueOnce(new TypeError('Connection closed before response'))
      .mockResolvedValueOnce(response({ detail: 'Job not found' }, 404));
    const { result } = renderHook(() => useOrchestrationLoop());
    await act(async () => { await result.current.submitLoop(payload); });
    await act(async () => {
      expect(await result.current.getLoopJob(payload.job_id, { recoverSubmission: true })).toBeNull();
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[1][0]).toContain(`/v1/agents/loop/${payload.job_id}`);
    expect(result.current.error).toBe('Connection closed before response');
    expect(result.current.loading).toBe(false);
  });

  it('recovers a matching persisted human-review job and clears the submission error', async () => {
    const job = persistedJob();
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(response({ detail: job }, 503))
      .mockResolvedValueOnce(response(job));
    const { result } = renderHook(() => useOrchestrationLoop());
    await act(async () => { await result.current.submitLoop(payload); });
    expect(result.current.error).not.toBeNull();
    await act(async () => {
      expect(await result.current.getLoopJob(payload.job_id, { recoverSubmission: true })).toEqual(job);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.error).toBeNull();
    expect(result.current.loading).toBe(false);
  });

  it.each([
    ['tenant-b', payload.job_id],
    ['tenant-a', 'different-job'],
  ])('does not recover a response bound to %s/%s', async (tenantId, jobId) => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(response({ detail: persistedJob(tenantId, jobId) }, 503));
    const { result } = renderHook(() => useOrchestrationLoop());
    await act(async () => { await result.current.submitLoop(payload); });
    await act(async () => {
      expect(await result.current.getLoopJob(payload.job_id, { recoverSubmission: true })).toBeNull();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('does not carry automatic recovery into a different tenant', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockRejectedValueOnce(new TypeError('Connection closed before response'));
    const { result, rerender } = renderHook(() => useOrchestrationLoop());
    await act(async () => { await result.current.submitLoop(payload); });
    mockUseTenant.mockReturnValue({ tenantId: 'tenant-b' } as ReturnType<typeof useTenant>);
    rerender();
    await act(async () => {
      expect(await result.current.getLoopJob(payload.job_id, { recoverSubmission: true })).toBeNull();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('keeps explicit status checks independent of submission recovery', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(response({ detail: { reason: 'forbidden' } }, 403))
      .mockResolvedValueOnce(response({ detail: 'Job not found' }, 404));
    const { result } = renderHook(() => useOrchestrationLoop());
    await act(async () => { await result.current.submitLoop(payload); });
    await act(async () => { await result.current.getLoopJob(payload.job_id); });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.error).toBe('Job not found');
  });
});
