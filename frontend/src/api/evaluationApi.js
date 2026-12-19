import { API_BASE, apiHeaders, apiRequest } from './client';

export const getEvaluationDashboard = () => apiRequest('/evaluation/dashboard');
export const startEvaluation = (body) => apiRequest('/evaluation/runs', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});
export const getEvaluationRun = (runId) => apiRequest(`/evaluation/runs/${encodeURIComponent(runId)}`);
export const uploadEvaluationDataset = (file) => {
  const form = new FormData();
  form.append('file', file);
  return apiRequest('/evaluation/dataset/import', { method: 'POST', body: form });
};
export const downloadEvaluationTemplate = () => apiRequest('/evaluation/dataset/template.csv');
export const downloadEvaluationResults = (runId) => apiRequest(`/evaluation/runs/${encodeURIComponent(runId)}/export.csv`);

export async function downloadCsv(path, filename) {
  const response = await fetch(`${API_BASE}${path}`, { headers: apiHeaders() });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.error?.message || `Download failed (${response.status})`);
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}
