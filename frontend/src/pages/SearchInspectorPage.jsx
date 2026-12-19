import { useState } from 'react';
import { Search } from 'lucide-react';
import { runHybridSearch } from '../api/qaApi';

function StageColumn({ title, subtitle, items, scoreField, rankField }) {
  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div>
        <strong>{title}</strong>
        <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>{subtitle}</div>
      </div>

      {items.length === 0 ? (
        <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>No hits.</div>
      ) : (
        items.map((item, idx) => (
          <div
            key={`${item.chunk_id}-${idx}`}
            style={{
              background: 'var(--bg-input)',
              border: '1px solid var(--border)',
              borderRadius: 8,
              padding: 10,
              fontSize: '0.8rem',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
              <span className="badge badge-info">
                #{item[rankField] ?? idx + 1} • Chunk {item.chunk_id}
              </span>
              <span style={{ color: '#93c5fd', fontWeight: 600 }}>
                {item[scoreField] != null ? Number(item[scoreField]).toFixed(4) : '—'}
              </span>
            </div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginBottom: 4 }}>
              {item.filename} {item.section_label ? `(${item.section_label})` : ''}
            </div>
            <div style={{ whiteSpace: 'pre-wrap' }}>
              {item.content.length > 260 ? `${item.content.slice(0, 260)}...` : item.content}
            </div>
          </div>
        ))
      )}
    </div>
  );
}

export default function SearchInspectorPage() {
  const [query, setQuery] = useState('');
  const [vectorK, setVectorK] = useState(20);
  const [bm25K, setBm25K] = useState(20);
  const [rerankN, setRerankN] = useState(5);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await runHybridSearch({
        query: query.trim(),
        vector_k: Number(vectorK),
        bm25_k: Number(bm25K),
        rerank_n: Number(rerankN),
      });
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Search &amp; Re-Ranking Inspector</h1>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Compare Dense FAISS vs. Sparse BM25 vs. RRF Fusion vs. BAAI/bge-reranker-base side-by-side
          </div>
        </div>
        {result && (
          <div style={{ display: 'flex', gap: 8 }}>
            <span className="badge badge-info">Retrieval: {result.timings_ms.retrieval_ms} ms</span>
            <span className="badge badge-success">Rerank: {result.timings_ms.rerank_ms} ms</span>
          </div>
        )}
      </header>

      <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        {error && <div className="alert-error">{error}</div>}

        <form onSubmit={handleSearch} className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input
            className="input"
            style={{ flex: 1, minWidth: 260 }}
            placeholder="Enter a test retrieval query..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Vec K:{' '}
            <input
              className="input"
              type="number"
              min="1"
              max="100"
              value={vectorK}
              onChange={(e) => setVectorK(e.target.value)}
              style={{ width: 64 }}
            />
          </label>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            BM25 K:{' '}
            <input
              className="input"
              type="number"
              min="1"
              max="100"
              value={bm25K}
              onChange={(e) => setBm25K(e.target.value)}
              style={{ width: 64 }}
            />
          </label>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Rerank N:{' '}
            <input
              className="input"
              type="number"
              min="1"
              max="25"
              value={rerankN}
              onChange={(e) => setRerankN(e.target.value)}
              style={{ width: 64 }}
            />
          </label>
          <button className="btn btn-primary" type="submit" disabled={loading || !query.trim()}>
            <Search size={15} /> {loading ? 'Searching...' : 'Inspect Pipeline'}
          </button>
        </form>

        {result && (
          <div className="grid-4">
            <StageColumn
              title="1. FAISS Dense"
              subtitle="all-MiniLM-L6-v2 cosine"
              items={result.vector_hits}
              scoreField="vector_score"
              rankField="vector_rank"
            />
            <StageColumn
              title="2. BM25 Sparse"
              subtitle="BM25Okapi keyword score"
              items={result.bm25_hits}
              scoreField="bm25_score"
              rankField="bm25_rank"
            />
            <StageColumn
              title="3. RRF Fusion"
              subtitle="Reciprocal Rank Fusion"
              items={result.rrf_hits}
              scoreField="rrf_score"
              rankField="rrf_rank"
            />
            <StageColumn
              title="4. Cross-Encoder"
              subtitle="BAAI/bge-reranker-base"
              items={result.reranked_results}
              scoreField="rerank_score"
              rankField="final_rank"
            />
          </div>
        )}
      </div>
    </>
  );
}
