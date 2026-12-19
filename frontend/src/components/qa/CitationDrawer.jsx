import { FileText } from 'lucide-react';

export default function CitationDrawer({ citations = [], timings }) {
  return (
    <div className="card chat-pane" style={{ overflowY: 'auto' }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: 12,
        }}
      >
        <strong style={{ fontSize: '0.95rem' }}>Evidence &amp; Citations ({citations.length})</strong>
        {timings && (
          <span className="badge badge-info">{timings.total_ms} ms</span>
        )}
      </div>

      {timings && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(3, 1fr)',
            gap: 6,
            marginBottom: 12,
            fontSize: '0.75rem',
            color: 'var(--text-secondary)',
          }}
        >
          <div className="card" style={{ padding: '6px 8px' }}>
            <div>Retrieval</div>
            <strong style={{ color: 'var(--text-primary)' }}>{timings.retrieval_ms} ms</strong>
          </div>
          <div className="card" style={{ padding: '6px 8px' }}>
            <div>Rerank</div>
            <strong style={{ color: 'var(--text-primary)' }}>{timings.rerank_ms} ms</strong>
          </div>
          <div className="card" style={{ padding: '6px 8px' }}>
            <div>LLM</div>
            <strong style={{ color: 'var(--text-primary)' }}>{timings.generation_ms} ms</strong>
          </div>
        </div>
      )}

      {citations.length === 0 ? (
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
          Ask a question to inspect the passages retrieved by FAISS + BM25 + RRF and scored by
          BAAI/bge-reranker-base. Reranker scores are raw relevance scores, not probabilities.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {citations.map((c, idx) => (
            <div
              key={`${c.chunk_id}-${idx}`}
              style={{
                background: 'var(--bg-input)',
                border: '1px solid var(--border)',
                borderRadius: 8,
                padding: 10,
                fontSize: '0.82rem',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 6,
                  marginBottom: 6,
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontWeight: 600 }}>
                  <FileText size={13} color="#4f8cff" />
                  [Source {idx + 1}] {c.filename}
                </span>
                {c.section_label && <span className="badge badge-info">{c.section_label}</span>}
              </div>

              <div style={{ color: 'var(--text-secondary)', fontSize: '0.74rem', marginBottom: 6 }}>
                Page {c.page_number ?? '—'} · Rerank raw score: {c.rerank_score != null ? c.rerank_score.toFixed(4) : '—'} • RRF:{' '}
                {c.rrf_score != null ? c.rrf_score.toFixed(4) : '—'} • Vec:{' '}
                {c.vector_score != null ? c.vector_score.toFixed(3) : '—'} • BM25:{' '}
                {c.bm25_score != null ? c.bm25_score.toFixed(2) : '—'}
              </div>

              <details>
                <summary style={{ cursor: 'pointer', color: 'var(--text-secondary)', marginBottom: 6 }}>
                  Supporting passage
                </summary>
                <div style={{ color: 'var(--text-primary)', whiteSpace: 'pre-wrap' }}>{c.content}</div>
              </details>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
