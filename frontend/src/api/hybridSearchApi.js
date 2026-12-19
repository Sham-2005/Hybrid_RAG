import { apiRequest } from './client';

export function searchHybrid(payload) {
  return apiRequest('/search/hybrid', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
