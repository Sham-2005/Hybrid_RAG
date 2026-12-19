import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, ArrowRight, FileText, Layers3, Search } from 'lucide-react';
import { getHealth, getStats } from '../api/systemApi';

export default function DashboardPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => { Promise.all([getHealth(), getStats()]).then(([health, stats]) => setData({ health, stats })).catch((e) => setError(e.message)); }, []);
  const cards = data ? [
    [FileText, 'Documents', data.stats.total_documents, `${data.stats.processed_documents} processed`],
    [Layers3, 'Text chunks', data.stats.total_chunks, `${data.stats.total_embedded_chunks} embedded`],
    [Activity, 'System', data.health.status, `SQLite ${data.health.sqlite}`],
  ] : [];
  return <>
    <header className="page-header"><div><div className="page-kicker">WORKSPACE OVERVIEW</div><h1>Dashboard</h1><div className="page-subtitle">Your local knowledge base at a glance.</div></div></header>
    <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {error && <div className="alert-error">{error}</div>}
      {!data && !error && <div className="card loading-state"><span className="spinner" /> Loading workspace…</div>}
      {data && <div className="grid-4">{cards.map(([Icon, label, value, meta]) => <article className="card dashboard-stat" key={label}><Icon size={19} /><div className="stat-label">{label}</div><strong>{value}</strong><small>{meta}</small></article>)}</div>}
      <section className="card"><div className="section-heading"><div><div className="page-kicker">GET STARTED</div><h2>Choose your next step</h2></div></div><div className="quick-actions">
        {[[FileText, 'Manage documents', 'Review files and extracted content.', '/documents'], [Search, 'Explore retrieval', 'Compare semantic and keyword results.', '/search'], [Activity, 'Evaluate retrieval', 'Measure results against human judgments.', '/evaluation']].map(([Icon, title, body, to]) => <Link to={to} className="quick-action" key={to}><Icon size={19} /><span><b>{title}</b><small>{body}</small></span><ArrowRight size={16} /></Link>)}
      </div></section>
      {data?.health && <section className="card"><div className="section-heading"><div><div className="page-kicker">LOCAL MODELS</div><h2>Retrieval pipeline</h2></div><Link to="/settings">Settings <ArrowRight size={14} /></Link></div><div className="pipeline-grid">{[['Embeddings', data.health.embedding_model.name, data.health.embedding_model.loaded], ['Vector index', `${data.health.embedding_model.faiss_vectors} vectors · inner product`, true], ['Keyword index', `${data.health.embedding_model.bm25_chunks} chunks`, true], ['Cross-encoder', data.health.embedding_model.reranker, data.health.embedding_model.reranker_loaded]].map(([name, detail, ready]) => <div className="pipeline-item" key={name}><span className={`status-dot ${ready ? 'ready' : ''}`} /><span><b>{name}</b><small>{detail}</small></span></div>)}</div></section>}
    </div>
  </>;
}
