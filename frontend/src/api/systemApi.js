import { apiRequest } from './client';

export function getHealth() {
  return apiRequest('/health');
}

export function getStats() {
  return apiRequest('/stats');
}
