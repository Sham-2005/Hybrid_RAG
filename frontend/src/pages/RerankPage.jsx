import { useState } from 'react';
import { Search } from 'lucide-react';
import { rerankSearch } from '../api/rerankApi';

function RankColumn({ title, subtitle, results, after = false }) {
  return (
    <section className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <header>
        <strong>{title}</strong>
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.76rem' }}>{subtitle}</div>
      </header>
      {!results.length ? (
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.84rem' }}>No candidates found.</div>
      ) : results.map((hit) => (
        <article key={hit.chunk_id} style={{ background: 'var(--bg-input)', border: '1px solid var(--border)', borderRadius: 8, padding: 11 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 10, alignItems: 'center', marginBottom: 6 }}>
            <span className="badge badge-info">
              {after ? `#${hit.new_rank} · was #${hit.original_rank}` : `#${hit.original_rank} · now #${hit.new_rank ?? '—'}`}
            </span>
            <strong style={{ color: '#93c5fd', fontSize: '0.8rem' }}>
              {hit.rerank_score == null ? '—' : hit.rerank_score.toFixed(4)}
            </strong>
          </div>
          <div style={{ color: 'var(--text-secondary)', fontSize: '0.76rem', marginBottom: 7 }}>
            {hit.document_name}{hit.page_number != null ? ` · Page ${hit.page_number}` : ''}
            <div>Original RRF rank #{hit.original_rank} · RRF score {hit.rrf_score?.toFixed(5) ?? '—'}</div>
          </div>
          <div style={{ whiteSpace: 'pre-wrap', fontSize: '0.82rem', lineHeight: 1.5 }}>{hit.content}</div>
        </article>
      ))}
    </section>
  );
}

export default function RerankPage() {
  const [query, setQuery] = useState('');
  const [candidateCount, setCandidateCount] = useState(20);
  const [topK, setTopK] = useState(5);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleSearch(event) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError('');
    try {
      setResult(await rerankSearch({
        query: query.trim(), candidate_count: Number(candidateCount), top_k: Number(topK),
      }));
    } catch (err) {
      setError(err.message || 'Cross-encoder reranking failed.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Cross-Encoder Reranking</h1>
          <div style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
            Reorder hybrid candidates with local BAAI/bge-reranker-base query-passage scoring.
          </div>
        </div>
        {result && <span className="badge badge-info">{result.total_ms} ms total</span>}
      </header>
      <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <form onSubmit={handleSearch} className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input className="input" aria-label="Rerank query" style={{ flex: 1, minWidth: 250 }}
            placeholder="Ask a question to rerank passages..." value={query}
            onChange={(event) => setQuery(event.target.value)} />
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Candidates <input className="input" aria-label="Candidate count" type="number" min="1" max="100" value={candidateCount}
              onChange={(event) => setCandidateCount(event.target.value)} style={{ width: 72 }} />
          </label>
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Final top K <input className="input" aria-label="Final result count" type="number" min="1" max="100" value={topK}
              onChange={(event) => setTopK(event.target.value)} style={{ width: 72 }} />
          </label>
          <button className="btn btn-primary" type="submit" disabled={loading || !query.trim()}>
            <Search size={15} /> {loading ? 'Scoring...' : 'Rerank passages'}
          </button>
        </form>
        <div className="card" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
          Cross-encoder scores are raw relevance scores, not probabilities or percentages. They are separate from FAISS cosine similarity and RRF scores.
        </div>
        {error && <div className="alert-error">{error}</div>}
        {result && (
          <>
            <div style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
              {result.candidate_count} hybrid candidates · retrieval {result.retrieval_ms} ms · reranking {result.rerank_ms} ms
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 12, alignItems: 'start' }}>
              <RankColumn title="Before Reranking" subtitle="RRF combined order · raw BGE score shown for comparison" results={result.original_hybrid_results} />
              <RankColumn title="After Reranking" subtitle="Top results ordered by BGE cross-encoder score" results={result.reranked_results} after />
            </div>
          </>
        )}
      </div>
    </>
  );
}
