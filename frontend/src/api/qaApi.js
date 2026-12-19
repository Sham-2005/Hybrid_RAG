import { API_BASE, ApiError, apiHeaders, apiRequest } from './client';

export function askQuestion(payload) {
  return apiRequest('/qa/ask', {
    method: 'POST',
    headers: apiHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
}

export async function streamQuestion(payload, handlers = {}) {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: apiHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      question: payload.query ?? payload.question,
      conversation_id: payload.session_uuid ?? payload.conversation_id,
      document_ids: payload.document_ids,
      top_k: payload.top_n ?? payload.top_k,
      temperature: payload.temperature,
      max_tokens: payload.max_tokens,
      top_p: payload.top_p,
    }),
  });

  if (!response.ok) {
    const errBody = await response.json().catch(() => null);
    throw new ApiError(
      errBody?.error?.message || `Streaming request failed (${response.status})`,
      response.status,
      errBody?.error?.code || 'STREAM_ERROR'
    );
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const dispatchEvent = (rawBlock) => {
    const lines = rawBlock.split('\n');
    let eventName = 'message';
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const parsed = JSON.parse(dataLines.join('\n'));
    if (eventName === 'citations' && handlers.onCitations) handlers.onCitations(parsed);
    if (eventName === 'delta' && handlers.onDelta) handlers.onDelta(parsed);
    if (eventName === 'done' && handlers.onDone) handlers.onDone(parsed);
    if (eventName === 'error' && handlers.onError) handlers.onError(parsed);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';
    for (const part of parts) {
      if (part.trim()) dispatchEvent(part);
    }
  }
  if (buffer.trim()) {
    dispatchEvent(buffer);
  }
}

export function listSessions() {
  return apiRequest('/qa/sessions');
}

export function getOllamaHealth() {
  return apiRequest('/chat/health');
}

export function getSessionDetail(sessionUuid) {
  return apiRequest(`/qa/sessions/${sessionUuid}`);
}

export function deleteSession(sessionUuid) {
  return apiRequest(`/qa/sessions/${sessionUuid}`, { method: 'DELETE' });
}

export function runHybridSearch(payload) {
  return apiRequest('/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
