import { useState } from 'react';
import { Search } from 'lucide-react';
import { searchHybrid } from '../api/hybridSearchApi';

function ResultColumn({ title, subtitle, results, kind }) {
  return (
    <section className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <header>
        <strong>{title}</strong>
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.76rem' }}>{subtitle}</div>
      </header>
      {!results.length ? (
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.84rem' }}>No matching passages.</div>
      ) : results.map((hit, index) => {
        const score = kind === 'bm25' ? hit.bm25_score : kind === 'faiss' ? hit.vector_score : hit.rrf_score;
        const rank = kind === 'bm25' ? hit.bm25_rank : kind === 'faiss' ? hit.vector_rank : hit.rrf_rank;
        const scoreLabel = kind === 'rrf' ? 'RRF' : kind === 'bm25' ? 'BM25' : 'Cosine';
        return (
          <article key={hit.chunk_id} style={{ background: 'var(--bg-input)', border: '1px solid var(--border)', borderRadius: 8, padding: 11 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 5 }}>
              <span className="badge badge-info">#{rank ?? index + 1} · {hit.chunk_id.slice(0, 12)}</span>
              <span style={{ color: '#93c5fd', fontWeight: 600, fontSize: '0.8rem' }}>
                {scoreLabel} {score == null ? '—' : Number(score).toFixed(4)}
              </span>
            </div>
            <div style={{ color: 'var(--text-secondary)', fontSize: '0.76rem', marginBottom: 7 }}>
              {hit.document_name}{hit.page_number != null ? ` · Page ${hit.page_number}` : ''}
              {kind === 'rrf' && <div>BM25 rank: {hit.bm25_rank ?? '—'} · FAISS rank: {hit.vector_rank ?? '—'}</div>}
            </div>
            <div style={{ whiteSpace: 'pre-wrap', fontSize: '0.82rem', lineHeight: 1.5 }}>{hit.content}</div>
          </article>
        );
      })}
    </section>
  );
}

export default function HybridSearchPage() {
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(20);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleSearch(event) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError('');
    try {
      setResult(await searchHybrid({ query: query.trim(), top_k: Number(topK) }));
    } catch (err) {
      setError(err.message || 'Hybrid retrieval failed.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Hybrid Retrieval</h1>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Compare BM25 keyword results, FAISS semantic matches, and their Reciprocal Rank Fusion.
          </div>
        </div>
        {result && <span className="badge badge-info">{result.retrieval_ms} ms</span>}
      </header>
      <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <form onSubmit={handleSearch} className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input className="input" aria-label="Search query" style={{ flex: 1, minWidth: 260 }}
            placeholder="Search with keywords or describe a concept..." value={query}
            onChange={(event) => setQuery(event.target.value)} />
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Combined top K:{' '}
            <input className="input" aria-label="Combined result count" type="number" min="1" max="100" value={topK}
              onChange={(event) => setTopK(event.target.value)} style={{ width: 76 }} />
          </label>
          <button className="btn btn-primary" type="submit" disabled={loading || !query.trim()}>
            <Search size={15} /> {loading ? 'Searching...' : 'Compare retrieval'}
          </button>
        </form>
        {error && <div className="alert-error">{error}</div>}
        {result && (
          <>
            <div style={{ color: 'var(--text-secondary)', fontSize: '0.84rem' }}>
              Results for <strong style={{ color: 'var(--text-primary)' }}>{result.query}</strong>
              {' · '}BM25 candidates: {result.bm25_candidates} · FAISS candidates: {result.vector_candidates}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))', gap: 12, alignItems: 'start' }}>
              <ResultColumn title="BM25 · Keyword" subtitle="Lexical term matching" results={result.bm25_results} kind="bm25" />
              <ResultColumn title="FAISS · Semantic" subtitle="all-MiniLM-L6-v2 cosine similarity" results={result.faiss_results} kind="faiss" />
              <ResultColumn title="Combined · RRF" subtitle="1 / (60 + rank), duplicate chunks merged" results={result.combined_results} kind="rrf" />
            </div>
          </>
        )}
      </div>
    </>
  );
}
