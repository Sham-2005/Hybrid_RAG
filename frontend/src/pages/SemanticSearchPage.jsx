import { useState } from 'react';
import { Search } from 'lucide-react';
import { searchSemantically } from '../api/semanticSearchApi';

export default function SemanticSearchPage() {
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(10);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleSearch(event) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError('');
    try {
      setResult(await searchSemantically({ query: query.trim(), top_k: Number(topK) }));
    } catch (err) {
      setError(err.message || 'Semantic search failed.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Semantic Search</h1>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Find passages by meaning with local all-MiniLM-L6-v2 embeddings.
          </div>
        </div>
        {result && <span className="badge badge-info">{result.search_ms} ms</span>}
      </header>
      <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <form onSubmit={handleSearch} className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input
            className="input"
            style={{ flex: 1, minWidth: 260 }}
            aria-label="Search query"
            placeholder="Ask a question or describe what you need..."
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
          <label style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Results:{' '}
            <input className="input" aria-label="Number of results" type="number" min="1" max="100" value={topK}
              onChange={(event) => setTopK(event.target.value)} style={{ width: 72 }} />
          </label>
          <button className="btn btn-primary" type="submit" disabled={loading || !query.trim()}>
            <Search size={15} /> {loading ? 'Searching...' : 'Search'}
          </button>
        </form>
        {error && <div className="alert-error">{error}</div>}
        {result && (
          <section aria-live="polite">
            <div style={{ marginBottom: 12, color: 'var(--text-secondary)', fontSize: '0.84rem' }}>
              Results for <strong style={{ color: 'var(--text-primary)' }}>{result.query}</strong>
              {' · '}{result.total} passages
            </div>
            {result.results.length === 0 ? (
              <div className="card">No matching passages. Add and process documents to build the semantic index.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                {result.results.map((hit) => (
                  <article className="card" key={hit.chunk_id}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, marginBottom: 8 }}>
                      <strong>{hit.document_name}</strong>
                      <span className="badge badge-info">Similarity {hit.similarity_score.toFixed(4)}</span>
                    </div>
                    <div style={{ color: 'var(--text-secondary)', fontSize: '0.78rem', marginBottom: 8 }}>
                      {hit.page_number != null ? `Page ${hit.page_number}` : 'Page unavailable'}
                      {' · '}Passage {hit.rank}
                    </div>
                    <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.55 }}>{hit.chunk_content}</div>
                  </article>
                ))}
              </div>
            )}
          </section>
        )}
      </div>
    </>
  );
}
