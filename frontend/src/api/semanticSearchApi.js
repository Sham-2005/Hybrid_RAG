import { apiRequest } from './client';

export function searchSemantically(payload) {
  return apiRequest('/search/semantic', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
