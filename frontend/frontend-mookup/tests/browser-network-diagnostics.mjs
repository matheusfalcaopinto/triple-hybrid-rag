// Independent, read-only Chromium evidence. Never records headers, bodies or URL queries.
export async function attachNetworkDiagnostics(page) {
  const session = await page.context().newCDPSession(page);
  const requests = new Map();
  const documents = [];
  const startedAt = Date.now();
  let mainFrameId;
  let mainLoaderId;

  session.on('Page.frameNavigated', ({ frame }) => {
    if (frame.parentId) return;
    mainFrameId = frame.id;
    mainLoaderId = frame.loaderId;
    documents.push({ frameId: frame.id, loaderId: frame.loaderId, atMs: Date.now() - startedAt });
  });
  session.on('Network.requestWillBeSent', (event) => {
    const path = new URL(event.request.url).pathname;
    if (!path.startsWith('/api/v1/')) return;
    requests.set(event.requestId, {
      requestId: event.requestId,
      frameId: event.frameId,
      loaderId: event.loaderId,
      path,
      method: event.request.method,
      type: event.type,
      state: 'pending',
      atMs: Date.now() - startedAt,
    });
  });
  for (const eventName of ['Network.loadingFinished', 'Network.loadingFailed']) {
    session.on(eventName, (event) => {
      const request = requests.get(event.requestId);
      if (!request) return;
      request.state = eventName === 'Network.loadingFinished' ? 'finished' : 'failed';
      request.endedAtMs = Date.now() - startedAt;
      if (eventName === 'Network.loadingFailed') {
        request.canceled = event.canceled === true;
        // CDP network error codes only, not arbitrary request/response text.
        request.errorCode = /^net::[A-Z_]+$/.test(event.errorText) ? event.errorText : 'other';
      }
    });
  }
  await session.send('Page.enable');
  await session.send('Network.enable');
  const { frameTree } = await session.send('Page.getFrameTree');
  mainFrameId = frameTree.frame.id;
  mainLoaderId = frameTree.frame.loaderId;

  return {
    snapshot() {
      return {
        mainFrameId,
        mainLoaderId,
        documents: documents.map((document) => ({ ...document })),
        requests: [...requests.values()].map((request) => ({ ...request })),
      };
    },
    async close() {
      await session.detach();
    },
  };
}
