export async function waitForPendingApiRequests(pendingApiRequests, timeout = 5_000) {
  if (!pendingApiRequests) return;
  const started = Date.now();
  while (Date.now() - started < timeout) {
    if (pendingApiRequests.size === 0) return;
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 50));
  }
  const pending = [...pendingApiRequests].map((request) => ({
    method: request.method(),
    path: new URL(request.url()).pathname,
    resourceType: request.resourceType(),
  }));
  throw new Error(
    `timed out waiting for ${pendingApiRequests.size} page API request(s) to settle: ${JSON.stringify(pending)}`
  );
}

// Initial dashboard only: an empty API set does not prove that EventSource.onopen
// has run. The application's existing Connected log follows its refetch dispatch.
export async function waitForInitialSseReconciliation(sseMonitor, pendingApiRequests, connectionTimeout = 5_000) {
  const started = Date.now();
  while (!(sseMonitor.connections > 0)) {
    if (Date.now() - started >= connectionTimeout) {
      throw new Error('timed out waiting for the initial dashboard SSE connection');
    }
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  await waitForPendingApiRequests(pendingApiRequests);
}
