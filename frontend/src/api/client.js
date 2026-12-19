const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1';
const API_KEY_STORAGE = 'retrievo.apiKey';

export function getApiKey() {
  return localStorage.getItem(API_KEY_STORAGE) || '';
}

export function setApiKey(value) {
  const clean = value.trim();
  if (clean) localStorage.setItem(API_KEY_STORAGE, clean);
  else localStorage.removeItem(API_KEY_STORAGE);
}

export function apiHeaders(headers = {}) {
  const key = getApiKey();
  return key ? { ...headers, 'X-API-Key': key } : headers;
}

export class ApiError extends Error {
  constructor(message, status, code = 'API_ERROR') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: apiHeaders(options.headers || {}),
  });
  const contentType = response.headers.get('content-type') || '';

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    let code = 'HTTP_ERROR';
    if (contentType.includes('application/json')) {
      const data = await response.json().catch(() => null);
      if (data?.error?.message) {
        message = data.error.message;
        code = data.error.code || code;
      } else if (data?.detail) {
        message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    }
    throw new ApiError(message, response.status, code);
  }

  if (response.status === 204) return null;
  if (contentType.includes('application/json')) {
    return response.json();
  }
  return response.text();
}

export { API_BASE };
