import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { getHealth, getStats } from '../api/systemApi';

export default function SystemPage() {
  const [health, setHealth] = useState(null);
  const [stats, setStats] = useState(null);
  const [error, setError] = useState('');

  const refresh = useCallback(async () => {
    setError('');
    try {
      const [h, s] = await Promise.all([getHealth(), getStats()]);
      setHealth(h);
      setStats(s);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return (
    <>
      <header className="page-header">
        <div>
          <h1>System Health &amp; Embedding Stats</h1>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Phase 1–2 SQLite persistence, token chunking, and local embedding status
          </div>
        </div>
        <button className="btn btn-secondary" onClick={refresh}>
          <RefreshCw size={15} /> Refresh
        </button>
      </header>

      <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        {error && <div className="alert-error">{error}</div>}

        {health && (
          <div className="grid-4">
            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Overall Status</div>
              <div style={{ marginTop: 6 }}>
                <span className={`badge ${health.status === 'healthy' ? 'badge-success' : 'badge-warning'}`}>
                  {health.status}
                </span>
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: 8 }}>
                SQLite: {health.sqlite}
              </div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Chunking Config</div>
              <div style={{ fontWeight: 600, marginTop: 6 }}>
                {health.chunking?.chunk_size_tokens} tokens ({health.chunking?.chunk_overlap_tokens} overlap)
              </div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Local Embedding Model</div>
              <div style={{ fontWeight: 600, marginTop: 6, fontSize: '0.88rem' }}>
                {health.embedding_model?.name}
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                Dim: {health.embedding_model?.dimension} • Batch: {health.embedding_model?.batch_size} •{' '}
                {health.embedding_model?.device}
              </div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Supported Formats</div>
              <div style={{ fontWeight: 600, marginTop: 6, textTransform: 'uppercase' }}>
                {health.supported_formats.join(', ')}
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                Max upload: {health.max_upload_size_mb} MB
              </div>
            </div>
          </div>
        )}

        {stats && (
          <div className="grid-4">
            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Processed Documents</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, marginTop: 4 }}>
                {stats.processed_documents} / {stats.total_documents}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Total Chunks</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, marginTop: 4 }}>{stats.total_chunks}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Embedded Chunks</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, marginTop: 4 }}>
                {stats.total_embedded_chunks}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Total Words</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, marginTop: 4 }}>{stats.total_words}</div>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
