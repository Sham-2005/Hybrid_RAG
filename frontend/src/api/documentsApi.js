import { API_BASE, ApiError, apiHeaders, apiRequest } from './client';

export function listDocuments({ status = '', limit = 50, offset = 0 } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (status) params.set('status', status);
  return apiRequest(`/documents?${params.toString()}`);
}

export function uploadDocument(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/documents/upload`);
    const headers = apiHeaders();
    Object.entries(headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && typeof onProgress === 'function') {
        const pct = Math.min(100, Math.round((event.loaded / event.total) * 100));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      let body = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        body = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        if (typeof onProgress === 'function') onProgress(100);
        resolve(body);
        return;
      }

      const message =
        body?.error?.message ||
        (typeof body?.detail === 'string' ? body.detail : null) ||
        `Upload failed with status ${xhr.status}`;
      const code = body?.error?.code || 'UPLOAD_ERROR';
      reject(new ApiError(message, xhr.status, code));
    };

    xhr.onerror = () => {
      reject(new ApiError('Network error while uploading document.', 0, 'NETWORK_ERROR'));
    };

    const formData = new FormData();
    formData.append('file', file);
    xhr.send(formData);
  });
}

export function getDocument(docId) {
  return apiRequest(`/documents/${docId}`);
}

export function getDocumentContent(docId) {
  return apiRequest(`/documents/${docId}/content`);
}

export function getDocumentChunks(docId, { limit = 100, offset = 0, includeEmbeddingPreview = true } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
    include_embedding_preview: String(includeEmbeddingPreview),
  });
  return apiRequest(`/documents/${docId}/chunks?${params.toString()}`);
}

export function reprocessDocument(docId, payload = {}) {
  return apiRequest(`/documents/${docId}/reprocess`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deleteDocument(docId) {
  return apiRequest(`/documents/${docId}`, { method: 'DELETE' });
}
