import { useEffect, useRef, useState } from 'react';
import { useLocation } from 'react-router-dom';
import { Plus, Send, Trash2 } from 'lucide-react';
import { listDocuments } from '../api/documentsApi';
import { deleteSession, getOllamaHealth, getSessionDetail, listSessions, streamQuestion } from '../api/qaApi';
import CitationDrawer from '../components/qa/CitationDrawer';

export default function ChatPage() {
  const location = useLocation();
  const [sessions, setSessions] = useState([]);
  const [activeSessionUuid, setActiveSessionUuid] = useState(null);
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [query, setQuery] = useState('');
  const [topN, setTopN] = useState(5);
  const [temperature, setTemperature] = useState(0.1);
  const [maxTokens, setMaxTokens] = useState(1024);
  const [topP, setTopP] = useState(0.9);
  const [ollamaHealth, setOllamaHealth] = useState(null);
  const [streaming, setStreaming] = useState(false);
  const [activeCitations, setActiveCitations] = useState([]);
  const [activeTimings, setActiveTimings] = useState(null);
  const [error, setError] = useState('');
  const endRef = useRef(null);

  const refreshSidebarData = async () => {
    try {
      const [sessData, docData] = await Promise.all([
        listSessions(),
        listDocuments({ status: 'processed', limit: 200 }),
      ]);
      setSessions(sessData);
      setDocuments(docData.items || []);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    refreshSidebarData();
    getOllamaHealth().then(setOllamaHealth).catch(() => setOllamaHealth(null));
  }, []);

  useEffect(() => {
    if (location.state?.sessionUuid) handleSelectSession(location.state.sessionUuid);
  }, [location.state?.sessionUuid]);

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: 'smooth' });
  }, [messages]);

  const handleSelectSession = async (uuid) => {
    setError('');
    try {
      const detail = await getSessionDetail(uuid);
      setActiveSessionUuid(uuid);
      setMessages(detail.messages || []);
      const lastAssistant = [...(detail.messages || [])].reverse().find((m) => m.role === 'assistant');
      setActiveCitations(lastAssistant?.citations || []);
      setActiveTimings(null);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleNewChat = () => {
    setActiveSessionUuid(null);
    setMessages([]);
    setActiveCitations([]);
    setActiveTimings(null);
    setError('');
  };

  const handleDeleteSession = async (uuid, e) => {
    e.stopPropagation();
    try {
      await deleteSession(uuid);
      if (uuid === activeSessionUuid) {
        handleNewChat();
      }
      await refreshSidebarData();
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleDocFilter = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || streaming) return;

    setError('');
    setStreaming(true);
    setQuery('');

    const userMsg = { id: `tmp-u-${Date.now()}`, role: 'user', content: trimmed };
    const assistantMsgId = `tmp-a-${Date.now()}`;
    const assistantPlaceholder = {
      id: assistantMsgId,
      role: 'assistant',
      content: '',
      citations: [],
    };
    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);

    try {
      await streamQuestion(
        {
          query: trimmed,
          session_uuid: activeSessionUuid,
          document_ids: selectedDocIds.length ? selectedDocIds : null,
          top_n: Number(topN),
          temperature: Number(temperature),
          max_tokens: Number(maxTokens),
          top_p: Number(topP),
        },
        {
          onCitations: (data) => {
            if (data.session_uuid) setActiveSessionUuid(data.session_uuid);
            setActiveCitations(data.citations || []);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, citations: data.citations || [] } : m
              )
            );
          },
          onDelta: (data) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, content: m.content + (data.token || '') } : m
              )
            );
          },
          onDone: (data) => {
            setActiveTimings(data.timings_ms || null);
          },
          onError: (data) => {
            setError(data.message || 'LLM generation failed.');
          },
        }
      );
      await refreshSidebarData();
    } catch (err) {
      setError(err.message);
      setMessages((prev) => prev.filter((m) => m.id !== assistantMsgId || m.content.length > 0));
    } finally {
      setStreaming(false);
    }
  };

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Q&amp;A Workspace</h1>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            FAISS + BM25 → RRF → BGE Reranker → {ollamaHealth?.configured_model || 'Local Ollama'}
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className={`badge ${ollamaHealth?.reachable && ollamaHealth?.model_available ? 'badge-success' : 'badge-info'}`}>
            {ollamaHealth?.reachable && ollamaHealth?.model_available
              ? 'Ollama ready'
              : ollamaHealth?.reachable ? 'Model missing' : 'Ollama unavailable'}
          </span>
          <label style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Top-N:{' '}
            <select
              className="select"
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value))}
              style={{ padding: '5px 8px' }}
            >
              {[3, 5, 8, 10].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <label style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Temp:{' '}
            <input
              className="input"
              type="number"
              min="0"
              max="1.5"
              step="0.1"
              value={temperature}
              onChange={(e) => setTemperature(e.target.value)}
              style={{ width: 68, padding: '5px 8px' }}
            />
          </label>
          <label style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Max tokens:{' '}
            <input className="input" type="number" min="64" max="8192" step="64" value={maxTokens}
              onChange={(e) => setMaxTokens(e.target.value)} style={{ width: 82, padding: '5px 8px' }} />
          </label>
          <label style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Top-p:{' '}
            <input className="input" type="number" min="0.1" max="1" step="0.05" value={topP}
              onChange={(e) => setTopP(e.target.value)} style={{ width: 68, padding: '5px 8px' }} />
          </label>
        </div>
      </header>

      <div className="page-content">
        {error && <div className="alert-error">{error}</div>}

        <div className="chat-layout">
          {/* Left column: sessions + document scope */}
          <div className="card chat-pane" style={{ gap: 12, overflowY: 'auto' }}>
            <button className="btn btn-primary" onClick={handleNewChat}>
              <Plus size={16} /> New Chat
            </button>

            <div>
              <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginBottom: 6 }}>
                RECENT SESSIONS
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {sessions.length === 0 ? (
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>No sessions yet.</div>
                ) : (
                  sessions.map((s) => (
                    <div
                      key={s.uuid}
                      onClick={() => handleSelectSession(s.uuid)}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 6,
                        padding: '8px 10px',
                        borderRadius: 8,
                        cursor: 'pointer',
                        background:
                          s.uuid === activeSessionUuid ? 'rgba(79,140,255,0.18)' : 'var(--bg-input)',
                        border: '1px solid var(--border)',
                        fontSize: '0.82rem',
                      }}
                    >
                      <span
                        style={{
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {s.title}
                      </span>
                      <button
                        className="btn btn-secondary"
                        style={{ padding: '2px 6px' }}
                        onClick={(e) => handleDeleteSession(s.uuid, e)}
                        title="Delete session"
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </div>

            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10 }}>
              <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginBottom: 6 }}>
                DOCUMENT SCOPE ({selectedDocIds.length || 'ALL'})
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {documents.length === 0 ? (
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    Upload &amp; index documents first.
                  </div>
                ) : (
                  documents.map((doc) => (
                    <label
                      key={doc.id}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 7,
                        fontSize: '0.8rem',
                        cursor: 'pointer',
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={selectedDocIds.includes(doc.id)}
                        onChange={() => toggleDocFilter(doc.id)}
                      />
                      <span
                        style={{
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {doc.filename}
                      </span>
                    </label>
                  ))
                )}
              </div>
            </div>
          </div>

          {/* Center column: chat thread */}
          <div className="card chat-pane">
            <div className="chat-messages">
              {messages.length === 0 ? (
                <div style={{ margin: 'auto', textAlign: 'center', color: 'var(--text-secondary)' }}>
                  <div style={{ fontSize: '1.05rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    Ask questions across your local documents
                  </div>
                  <p style={{ fontSize: '0.86rem', maxWidth: 440 }}>
                    Retrievo AI retrieves evidence using FAISS + BM25 + RRF, reranks with BAAI/bge-reranker-base,
                    and generates cited answers locally with Ollama. Source passages appear in the evidence panel.
                  </p>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`msg-bubble ${msg.role === 'user' ? 'msg-user' : 'msg-assistant'}`}
                    onClick={() => {
                      if (msg.role === 'assistant' && msg.citations?.length) {
                        setActiveCitations(msg.citations);
                      }
                    }}
                  >
                    <div
                      style={{
                        fontSize: '0.72rem',
                        fontWeight: 600,
                        color: 'var(--text-secondary)',
                        marginBottom: 4,
                      }}
                    >
                      {msg.role === 'user' ? 'YOU' : 'RETRIEVO AI'}
                    </div>
                    <div>{msg.content || (streaming ? 'Thinking...' : '')}</div>
                  </div>
                ))
              )}
              <div ref={endRef} />
            </div>

            <form
              onSubmit={handleSubmit}
              style={{
                display: 'flex',
                gap: 10,
                paddingTop: 12,
                borderTop: '1px solid var(--border)',
                marginTop: 10,
              }}
            >
              <input
                className="input"
                style={{ flex: 1 }}
                placeholder="Ask a question about your uploaded documents..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                disabled={streaming}
              />
              <button className="btn btn-primary" type="submit" disabled={streaming || !query.trim()}>
                <Send size={15} /> {streaming ? 'Generating...' : 'Ask'}
              </button>
            </form>
          </div>

          {/* Right column: citations */}
          <CitationDrawer citations={activeCitations} timings={activeTimings} />
        </div>
      </div>
    </>
  );
}
