import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, MessageSquare, Trash2 } from 'lucide-react';
import { deleteSession, getSessionDetail, listSessions } from '../api/qaApi';

export default function HistoryPage() {
  const [sessions, setSessions] = useState([]);
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState('');
  const navigate = useNavigate();
  async function refresh() { try { setSessions(await listSessions()); } catch (e) { setError(e.message); } }
  useEffect(() => { refresh(); }, []);
  async function open(uuid) { try { setSelected(await getSessionDetail(uuid)); setError(''); } catch (e) { setError(e.message); } }
  async function remove(uuid) { try { await deleteSession(uuid); if (selected?.session?.uuid === uuid) setSelected(null); await refresh(); } catch (e) { setError(e.message); } }
  return <><header className="page-header"><div><div className="page-kicker">SAVED WORK</div><h1>Conversation history</h1><div className="page-subtitle">Revisit previous questions, answers, and citations.</div></div></header><div className="page-content">{error && <div className="alert-error">{error}</div>}<div className="history-layout"><section className="card history-list"><h2>Conversations <span>{sessions.length}</span></h2>{sessions.length === 0 ? <p className="page-subtitle">No conversations yet. <Link to="/chat">Start a chat</Link>.</p> : sessions.map((item) => <div className={`history-row ${selected?.session?.uuid === item.uuid ? 'selected' : ''}`} key={item.uuid}><button onClick={() => open(item.uuid)}><MessageSquare size={16} /><span><b>{item.title}</b><small>{item.updated_at || item.created_at}</small></span></button><button className="icon-button" title="Delete conversation" onClick={() => remove(item.uuid)}><Trash2 size={15} /></button></div>)}</section><section className="card history-detail">{selected ? <><div className="section-heading"><div><div className="page-kicker">{selected.session.title}</div><h2>Conversation</h2></div><button className="btn btn-primary" onClick={() => navigate('/chat', { state: { sessionUuid: selected.session.uuid } })}>Continue in chat <ArrowRight size={15} /></button></div>{selected.messages.map((message) => <article className={`history-message ${message.role}`} key={message.id}><small>{message.role === 'assistant' ? 'RETRIEVO AI' : 'YOU'}</small><p>{message.content}</p>{message.citations?.length > 0 && <div className="citation-tags">{message.citations.map((cite) => <span key={cite.chunk_id}>{cite.document_name}{cite.page_number ? ` · p. ${cite.page_number}` : ''}</span>)}</div>}</article>)}</> : <div className="empty-state"><MessageSquare size={26} /><p>Select a conversation to view it.</p></div>}</section></div></div></>;
}
