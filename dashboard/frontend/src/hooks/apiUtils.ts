const configuredApiBase = import.meta.env?.VITE_API_BASE_URL ?? import.meta.env?.VITE_API_BASE;

function cleanBase(base: string): string {
	return base.trim().replace(/\/+$/, '');
}

function explicitBaseForPath(base: string | undefined, path: 'api' | 'v1'): string | null {
	if (!base?.trim()) return null;

	const cleaned = cleanBase(base);
	if (cleaned.endsWith('/api')) {
		return path === 'api' ? cleaned : `${cleaned.slice(0, -4)}/v1`;
	}
	if (cleaned.endsWith('/v1')) {
		return path === 'v1' ? cleaned : `${cleaned.slice(0, -3)}/api`;
	}

	return `${cleaned}/${path}`;
}

export function getApiBase(
	_isDev: boolean = Boolean(import.meta.env?.DEV),
	_hostname = typeof window !== 'undefined' ? window.location.hostname : 'localhost',
	explicitBase: string | undefined = configuredApiBase,
): string {
	void _isDev;
	void _hostname;
	return explicitBaseForPath(explicitBase, 'api') ?? '/api';
}

export function getV1Base(
	_isDev: boolean = Boolean(import.meta.env?.DEV),
	_hostname = typeof window !== 'undefined' ? window.location.hostname : 'localhost',
	explicitBase: string | undefined = configuredApiBase,
): string {
	void _isDev;
	void _hostname;
	return explicitBaseForPath(explicitBase, 'v1') ?? '/v1';
}

export const API_BASE = getApiBase();
export const V1_BASE = getV1Base();

export function mergeHeaders(...headersList: Array<HeadersInit | undefined>): Headers {
	const merged = new Headers();
	for (const headers of headersList) {
		if (!headers) continue;
		new Headers(headers).forEach((value, key) => {
			merged.set(key, value);
		});
	}
	return merged;
}

export function tenantRequestHeaders(
	tenantId?: string | null,
	subjectId?: string | null,
): Headers {
	const headers = new Headers();
	if (tenantId?.trim()) {
		headers.set('X-Tenant-ID', tenantId.trim());
	}
	if (subjectId?.trim()) {
		headers.set('X-Subject-ID', subjectId.trim());
	}
	return headers;
}

export function resolveApiUrl(
	endpoint: string,
	apiBase: string = API_BASE,
	v1Base: string = V1_BASE,
): string {
	if (endpoint.startsWith('/v1')) {
		const v1Path = endpoint.slice(3) || '/';
		return `${v1Base}${v1Path}`;
	}

	return `${apiBase}${endpoint}`;
}

export async function readJsonResponse<T>(response: Response): Promise<T | undefined> {
	if (response.status === 204 || response.status === 205) {
		return undefined;
	}

	const contentLength = response.headers.get('content-length');
	if (contentLength === '0') {
		return undefined;
	}

	const text = await response.text();
	if (text.trim().length === 0) {
		return undefined;
	}

	return JSON.parse(text) as T;
}

export interface SseMessage {
	event: string;
	data: string;
}

export async function readSseMessages(
	response: Response,
	onMessage: (message: SseMessage) => void,
): Promise<void> {
	if (!response.body) {
		throw new Error('Streaming response has no body');
	}

	const reader = response.body.getReader();
	const decoder = new TextDecoder();
	let buffer = '';

	const dispatch = (rawEvent: string) => {
		const lines = rawEvent.split(/\r?\n/);
		let event = 'message';
		const data: string[] = [];
		for (const line of lines) {
			if (!line || line.startsWith(':')) continue;
			const separator = line.indexOf(':');
			const field = separator === -1 ? line : line.slice(0, separator);
			const rawValue = separator === -1 ? '' : line.slice(separator + 1);
			const value = rawValue.startsWith(' ') ? rawValue.slice(1) : rawValue;
			if (field === 'event') event = value;
			if (field === 'data') data.push(value);
		}
		if (data.length > 0) {
			onMessage({ event, data: data.join('\n') });
		}
	};

	while (true) {
		const { done, value } = await reader.read();
		buffer += decoder.decode(value, { stream: !done });
		const events = buffer.split(/\r?\n\r?\n/);
		buffer = events.pop() ?? '';
		try {
			for (const event of events) {
				dispatch(event);
			}
		} catch (err) {
			await reader.cancel().catch(() => undefined);
			throw err;
		}
		if (done) break;
	}

	const trailing = buffer.trim();
	if (trailing) {
		try {
			dispatch(trailing);
		} catch (err) {
			await reader.cancel().catch(() => undefined);
			throw err;
		}
	}
}
