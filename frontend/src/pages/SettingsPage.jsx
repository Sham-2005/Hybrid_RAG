import { useEffect, useState } from 'react';
import { KeyRound, Save } from 'lucide-react';
import { getApiKey, setApiKey } from '../api/client';
import { getHealth } from '../api/systemApi';
import { getOllamaHealth } from '../api/qaApi';

export default function SettingsPage() {
  const [key, setKey] = useState(getApiKey());
  const [saved, setSaved] = useState(false);
  const [health, setHealth] = useState(null);
  const [ollama, setOllama] = useState(null);
  useEffect(() => { getHealth().then(setHealth).catch(() => {}); getOllamaHealth().then(setOllama).catch(() => {}); }, []);
  async function save(event) {
    event.preventDefault(); setApiKey(key); setSaved(true); window.setTimeout(() => setSaved(false), 2500);
    try { const [runtime, ollamaStatus] = await Promise.all([getHealth(), getOllamaHealth()]); setHealth(runtime); setOllama(ollamaStatus); } catch { /* API key has still been saved; status can be refreshed on reload. */ }
  }
  return <><header className="page-header"><div><div className="page-kicker">PREFERENCES & CONNECTIONS</div><h1>Settings</h1><div className="page-subtitle">Configure how this browser connects to your local Retrievo service.</div></div></header><div className="page-content settings-grid">
    <section className="card"><div className="settings-icon"><KeyRound size={19} /></div><h2>API access</h2><p className="page-subtitle">If the backend is configured with <code>API_KEY</code>, enter the same key here. It is stored in this browser’s local storage and sent with API requests.</p><form onSubmit={save} className="settings-form"><label htmlFor="api-key">Retrievo API key</label><input id="api-key" className="input" type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} placeholder="Paste the configured API key"/><button className="btn btn-primary" type="submit"><Save size={15} /> {saved ? 'Saved' : 'Save in this browser'}</button></form><div className="settings-note">The key is available to this browser session’s JavaScript. Use this single-user local app on a trusted machine.</div></section>
    <section className="card"><div className="page-kicker">CONNECTED SERVICES</div><h2>Local runtime</h2><div className="settings-status"><span>Backend</span><strong className={health?.status === 'healthy' ? 'text-success' : ''}>{health?.status || 'Checking…'}</strong></div><div className="settings-status"><span>Embedding model</span><strong>{health?.embedding_model?.name || 'Unavailable'}</strong></div><div className="settings-status"><span>Cross-encoder</span><strong>{health?.embedding_model?.reranker || 'Unavailable'}</strong></div><div className="settings-status"><span>Ollama</span><strong>{ollama?.model_available ? `${ollama.configured_model} ready` : ollama?.reachable ? 'Model missing' : 'Unavailable'}</strong></div><div className="settings-status"><span>Upload limit</span><strong>{health?.max_upload_size_mb ? `${health.max_upload_size_mb} MB` : 'Unavailable'}</strong></div></section>
    <section className="card"><div className="page-kicker">LOCAL MODEL CONFIGURATION</div><h2>Model settings</h2><p className="page-subtitle">Set these backend environment values before startup. Model weights are cached on local storage.</p><pre className="config-snippet">EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2<br/>RERANKER_MODEL_NAME=BAAI/bge-reranker-base<br/>OLLAMA_MODEL=llama3.1<br/>OLLAMA_BASE_URL=http://localhost:11434</pre></section>
  </div></>;
}
