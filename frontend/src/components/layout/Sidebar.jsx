import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Clock,
  Database,
  FileText,
  Home,
  LayoutDashboard,
  MessageSquare,
  Search,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home },
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/documents', label: 'Documents', icon: FileText },
  { to: '/upload', label: 'Upload', icon: Upload },
  { to: '/search', label: 'Hybrid Search', icon: Search },
  { to: '/search/semantic', label: 'Semantic Search', icon: Sparkles },
  { to: '/search/rerank', label: 'Reranker', icon: SlidersHorizontal },
  { to: '/chat', label: 'Chat Q&A', icon: MessageSquare },
  { to: '/evaluation', label: 'Evaluation', icon: BarChart3 },
  { to: '/history', label: 'History', icon: Clock },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/system', label: 'System Status', icon: Activity },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <Database size={24} color="#4f8cff" />
        <div>
          <div className="brand-title">Retrievo AI</div>
          <div className="brand-subtitle">Local Hybrid RAG</div>
        </div>
      </div>

      <nav className="nav-list" aria-label="Main navigation" style={{ overflowY: 'auto' }}>
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
          >
            <Icon size={16} />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div>Embedder: all-MiniLM-L6-v2</div>
        <div>Reranker: bge-reranker-base</div>
        <div>LLM: Ollama (Llama 3.1)</div>
      </div>
    </aside>
  );
}
