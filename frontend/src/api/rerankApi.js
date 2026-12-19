import { apiRequest } from './client';

export function rerankSearch(payload) {
  return apiRequest('/search/rerank', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
