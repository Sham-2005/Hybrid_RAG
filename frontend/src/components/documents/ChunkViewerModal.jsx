import { useState } from 'react';
import { X } from 'lucide-react';

export default function ChunkViewerModal({ doc, segments = [], chunks = [], loading, onClose }) {
  const [tab, setTab] = useState('chunks');
  if (!doc) return null;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div
          style={{
            padding: '14px 18px',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <strong>{doc.filename}</strong>
            <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              {doc.file_type.toUpperCase()} • {doc.word_count} words
              {doc.page_count != null ? ` • ${doc.page_count} page(s)` : ''} • {segments.length} segment(s) •{' '}
              {chunks.length} chunk(s)
            </div>
          </div>
          <button className="btn btn-secondary" onClick={onClose} aria-label="Close modal">
            <X size={16} />
          </button>
        </div>

        <div
          style={{
            display: 'flex',
            gap: 8,
            padding: '10px 18px',
            borderBottom: '1px solid var(--border)',
            background: 'var(--bg-card)',
          }}
        >
          <button
            className={`btn ${tab === 'chunks' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setTab('chunks')}
          >
            Chunks &amp; Embeddings ({chunks.length})
          </button>
          <button
            className={`btn ${tab === 'segments' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setTab('segments')}
          >
            Extracted Segments ({segments.length})
          </button>
        </div>

        <div style={{ padding: 18, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 12 }}>
          {loading ? (
            <div style={{ color: 'var(--text-secondary)' }}>Loading document data...</div>
          ) : tab === 'chunks' ? (
            chunks.length === 0 ? (
              <div style={{ color: 'var(--text-secondary)' }}>No chunks available.</div>
            ) : (
              chunks.map((chunk) => (
                <div key={chunk.chunk_id || chunk.id} className="card" style={{ padding: 12 }}>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      flexWrap: 'wrap',
                      gap: 8,
                      fontSize: '0.78rem',
                      color: 'var(--text-secondary)',
                      marginBottom: 6,
                    }}
                  >
                    <span>
                      Chunk #{chunk.chunk_index + 1} ({chunk.token_count} tokens)
                      {chunk.page_number != null ? ` • Page ${chunk.page_number}` : ''}
                      {chunk.section_label && chunk.section_label !== `Page ${chunk.page_number}`
                        ? ` • ${chunk.section_label}`
                        : ''}
                    </span>
                    <span className="badge badge-info">
                      {chunk.embedding_status}
                      {chunk.embedding_dim ? ` • ${chunk.embedding_dim}d` : ''}
                      {chunk.embedding_norm != null ? ` • ||v||=${chunk.embedding_norm}` : ''}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.88rem', whiteSpace: 'pre-wrap' }}>{chunk.chunk_content}</div>
                  {chunk.embedding_preview && (
                    <div style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginTop: 8 }}>
                      Vector preview: [{chunk.embedding_preview.join(', ')}, ...]
                    </div>
                  )}
                </div>
              ))
            )
          ) : segments.length === 0 ? (
            <div style={{ color: 'var(--text-secondary)' }}>No extracted segments available.</div>
          ) : (
            segments.map((seg) => (
              <div key={seg.id} className="card" style={{ padding: 12 }}>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: '0.78rem',
                    color: 'var(--text-secondary)',
                    marginBottom: 6,
                  }}
                >
                  <span>
                    Segment #{seg.segment_index + 1}
                    {seg.page_number != null ? ` • Page ${seg.page_number}` : ''}
                    {seg.section_label && seg.section_label !== `Page ${seg.page_number}`
                      ? ` • ${seg.section_label}`
                      : ''}
                  </span>
                  <span>{seg.word_count} words</span>
                </div>
                <div style={{ fontSize: '0.88rem', whiteSpace: 'pre-wrap' }}>{seg.content}</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
