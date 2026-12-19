import { Link } from 'react-router-dom';
import { ArrowRight, Database, FileSearch, MessageSquareText, ShieldCheck, Sparkles } from 'lucide-react';

const FEATURES = [
  [FileSearch, 'Search with evidence', 'Compare keyword, vector, and hybrid retrieval, then inspect source passages.'],
  [MessageSquareText, 'Ask your documents', 'Get locally generated answers with page citations and expandable evidence.'],
  [ShieldCheck, 'Keep data local', 'Documents, embeddings, indexes, and conversations stay in your configured storage.'],
];

export default function LandingPage() {
  return <div className="landing-page">
    <section className="landing-hero">
      <div className="landing-eyebrow"><Sparkles size={15} /> PRIVATE, LOCAL DOCUMENT INTELLIGENCE</div>
      <h1>Find the answer<br /><span>inside your documents.</span></h1>
      <p>Retrievo AI brings your files together with semantic search, keyword retrieval, reranking, and cited local chat.</p>
      <div className="landing-actions"><Link className="btn btn-primary" to="/dashboard">Open dashboard <ArrowRight size={16} /></Link><Link className="btn" to="/upload">Upload documents</Link></div>
      <div className="landing-orbit"><div className="orbit-core"><Database size={30} /></div><span className="orbit-node orbit-one">BM25</span><span className="orbit-node orbit-two">FAISS</span><span className="orbit-node orbit-three">Local LLM</span></div>
    </section>
    <section className="landing-features">{FEATURES.map(([Icon, title, body]) => <article className="card feature-card" key={title}><div className="feature-icon"><Icon size={20} /></div><h2>{title}</h2><p>{body}</p></article>)}</section>
    <footer className="landing-footer">Local-first retrieval augmented generation <span>•</span> SQLite <span>•</span> Ollama</footer>
  </div>;
}
