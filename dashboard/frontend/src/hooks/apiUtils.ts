const isDevEnvironment = Boolean(import.meta.env?.DEV);

const getHostname = () =>
	typeof window !== 'undefined' ? window.location.hostname : 'localhost';

export function getApiBase(
	isDev: boolean = isDevEnvironment,
	hostname: string = getHostname(),
): string {
	if (isDev) {
		return '/api';
	}

	return `https://${hostname}:8009/api`;
}

export function getV1Base(
	isDev: boolean = isDevEnvironment,
	hostname: string = getHostname(),
): string {
	if (isDev) {
		return '/v1';
	}

	return `https://${hostname}:8009/v1`;
}

export const API_BASE = getApiBase();
export const V1_BASE = getV1Base();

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
