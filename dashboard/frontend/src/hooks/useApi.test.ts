import { afterEach, describe, expect, it, vi } from 'vitest';

import { fetchApi } from './useApi';

describe('fetchApi error formatting', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('surfaces object detail payloads without rendering [object Object]', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue({
      ok: false,
      status: 403,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: () => Promise.resolve(JSON.stringify({
        detail: {
          code: 'admin_required',
          required_role: 'admin',
        },
      })),
    } as Response);

    await expect(fetchApi('/v1/admin/workers')).rejects.toThrow(
      '{"code":"admin_required","required_role":"admin"}',
    );
  });
});
