import { useCallback, useEffect, useState } from 'react';
import { Download, Play, Upload } from 'lucide-react';
import { getEvaluationDashboard, getEvaluationRun, startEvaluation, uploadEvaluationDataset, downloadCsv } from '../api/evaluationApi';

const METRICS = ['precision_at_k', 'recall_at_k', 'mrr', 'ndcg_at_k'];
const LABELS = {
  faiss_vector: 'FAISS Vector', bm25_keyword: 'BM25 Keyword',
  hybrid_rrf: 'Hybrid RRF', hybrid_reranked: 'Hybrid + Reranker',
};
const fmt = (value, digits = 3) => value == null ? 'Not evaluated' : Number(value).toFixed(digits);

export default function EvaluationPage() {
  const [dashboard, setDashboard] = useState(null);
  const [run, setRun] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [topK, setTopK] = useState(5);
  const [candidateCount, setCandidateCount] = useState(20);
  const [evaluateAnswers, setEvaluateAnswers] = useState(true);
  const [downloadError, setDownloadError] = useState('');
  async function download(path, filename) { try { setDownloadError(''); await downloadCsv(path, filename); } catch (err) { setDownloadError(err.message); } }

  const refresh = useCallback(async () => {
    const data = await getEvaluationDashboard();
    setDashboard(data);
    if (data.latest_run) setRun(data.latest_run);
  }, []);

  useEffect(() => { refresh().catch((err) => setError(err.message)); }, [refresh]);
  useEffect(() => {
    if (!run || !['queued', 'running'].includes(run.status)) return undefined;
    const timer = setInterval(async () => {
      try { setRun(await getEvaluationRun(run.run_id)); } catch (err) { setError(err.message); }
    }, 2000);
    return () => clearInterval(timer);
  }, [run?.run_id, run?.status]);

  async function importFile(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setBusy(true); setError(''); setNotice('');
    try {
      const result = await uploadEvaluationDataset(file);
      setNotice(`Imported ${result.queries_imported} queries and ${result.judgments_imported} judgments.`);
      await refresh();
    } catch (err) { setError(err.message); }
    finally { setBusy(false); event.target.value = ''; }
  }

  async function executeRun() {
    setBusy(true); setError(''); setNotice('');
    try {
      const accepted = await startEvaluation({ top_k: Number(topK), candidate_count: Number(candidateCount), answer_evaluation: evaluateAnswers });
      setNotice(`Evaluation ${accepted.run_id} queued.`);
      setRun({ run_id: accepted.run_id, status: accepted.status });
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }

  const dataset = dashboard?.dataset;
  const metricsByExperiment = Object.fromEntries((run?.experiments || []).map((item) => [item.experiment, item]));
  const displayK = run?.top_k ?? Number(topK);
  const chartMax = Math.max(0.01, ...Object.values(metricsByExperiment).map((item) => item.ndcg_at_k || 0));

  return <>
    <header className="page-header"><div><h1>Retrieval Evaluation</h1><div style={{ color: 'var(--text-secondary)', fontSize: '.82rem' }}>Compare four retrieval systems with identical human-judged queries.</div></div>
      {run && <span className="badge badge-info">{run.status}</span>}</header>
    <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <section className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
          <div><strong>Judged dataset</strong><div style={{ color: 'var(--text-secondary)', fontSize: '.82rem', marginTop: 4 }}>
            {dataset ? `${dataset.judged_query_count} / ${dataset.minimum_queries} minimum queries · ${dataset.judgment_count} graded chunk labels · ${dataset.stale_judgment_count} stale references` : 'Loading…'}
          </div></div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button className="btn" onClick={() => download('/evaluation/dataset/template.csv', 'retrievo-evaluation-template.csv')}><Download size={15} /> CSV template</button>
            <label className="btn" style={{ cursor: 'pointer' }}><Upload size={15} /> Import judgments<input type="file" accept=".csv,text/csv" onChange={importFile} hidden disabled={busy} /></label>
          </div>
        </div>
        <div style={{ color: 'var(--text-secondary)', fontSize: '.78rem', marginTop: 12 }}>Each row judges one chunk for one query: 0 = irrelevant, 1 = marginal, 2 = relevant, 3 = highly relevant. Use stable chunk UUIDs from the current SQLite corpus. Queries need at least one positive judgment. Create labels from real reviewer assessment; no sample judgments are supplied.</div>
      </section>

      <section className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
        <label>Metric K <input className="input" type="number" min="1" max="100" value={topK} onChange={(e) => setTopK(e.target.value)} style={{ width: 82, marginLeft: 7 }} /></label>
        <label>Candidate count <input className="input" type="number" min={topK} max="100" value={candidateCount} onChange={(e) => setCandidateCount(e.target.value)} style={{ width: 90, marginLeft: 7 }} /></label>
        <label style={{ display: 'flex', gap: 7, alignItems: 'center' }}><input type="checkbox" checked={evaluateAnswers} onChange={(e) => setEvaluateAnswers(e.target.checked)} /> Generate and judge answers with local Ollama</label>
        <button className="btn btn-primary" onClick={executeRun} disabled={busy || !dataset?.ready || ['queued', 'running'].includes(run?.status)}><Play size={15} /> Run all experiments</button>
        {!dataset?.ready && <span style={{ color: 'var(--warning)', fontSize: '.8rem' }}>Need 100 fully judged queries with live chunk references.</span>}
      </section>
      {notice && <div className="badge badge-success">{notice}</div>}{error && <div className="alert-error">{error}</div>}{downloadError && <div className="alert-error">{downloadError}</div>}

      <section className="grid-4">
        {[
          ['Queries tested', run ? `${run.experiments?.[0]?.successful_query_count ?? 0} / ${run.query_count}` : null],
          [`Precision@${displayK}`, metricsByExperiment.hybrid_reranked?.precision_at_k], [`Recall@${displayK}`, metricsByExperiment.hybrid_reranked?.recall_at_k],
          ['MRR', metricsByExperiment.hybrid_reranked?.mrr], [`NDCG@${displayK}`, metricsByExperiment.hybrid_reranked?.ndcg_at_k],
          ['Avg retrieval latency', metricsByExperiment.hybrid_reranked?.average_retrieval_ms == null ? null : `${fmt(metricsByExperiment.hybrid_reranked.average_retrieval_ms, 1)} ms`],
          ['Avg response latency', metricsByExperiment.hybrid_reranked?.average_end_to_end_ms == null ? null : `${fmt(metricsByExperiment.hybrid_reranked.average_end_to_end_ms, 1)} ms`],
          ['Reranking Δ NDCG@5', run?.reranking_improvement?.ndcg_at_k],
        ].map(([label, value]) => <div className="card" key={label}><div style={{ color: 'var(--text-secondary)', fontSize: '.78rem' }}>{label}</div><strong style={{ fontSize: '1.2rem' }}>{value == null ? 'Not evaluated' : typeof value === 'number' ? fmt(value) : value}</strong></div>)}
      </section>

      <section className="card" style={{ overflowX: 'auto' }}><div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}><h2 style={{ fontSize: '1rem', margin: 0 }}>Experiment comparison</h2>{run && <button className="btn" onClick={() => download(`/evaluation/runs/${encodeURIComponent(run.run_id)}/export.csv`, `${run.run_id}-results.csv`)}><Download size={15} /> Export results CSV</button>}</div>
        <table className="table" style={{ marginTop: 12, width: '100%', minWidth: 800 }}><thead><tr><th>Experiment</th><th>Completed / failed</th><th>Precision@{displayK}</th><th>Recall@{displayK}</th><th>MRR</th><th>NDCG@{displayK}</th><th>Retrieval ms</th><th>Rerank ms</th></tr></thead><tbody>
          {Object.entries(LABELS).map(([key, label]) => { const item = metricsByExperiment[key]; return <tr key={key}><td>{label}</td><td>{item ? `${item.successful_query_count} / ${item.failed_query_count}` : 'Not evaluated'}</td>{METRICS.map((metric) => <td key={metric}>{fmt(item?.[metric])}</td>)}<td>{fmt(item?.average_retrieval_ms, 1)}</td><td>{fmt(item?.average_rerank_ms, 1)}</td></tr>; })}
        </tbody></table>
        <div style={{ marginTop: 18 }}><strong style={{ fontSize: '.86rem' }}>NDCG comparison</strong>{Object.entries(LABELS).map(([key, label]) => { const value = metricsByExperiment[key]?.ndcg_at_k; return <div key={key} className="eval-bar-row"><span>{label}</span><div className="eval-bar-track"><div className="eval-bar" style={{ width: value == null ? '0%' : `${(value / chartMax) * 100}%` }} /></div><span>{fmt(value)}</span></div>; })}</div>
      </section>

      {run?.failed_cases?.length > 0 && <section className="card"><h2 style={{ fontSize: '1rem', marginTop: 0 }}>Failed cases ({run.failed_cases.length})</h2>{run.failed_cases.slice(0, 50).map((item, i) => <details key={`${item.query_key}-${item.experiment}-${i}`} style={{ borderTop: '1px solid var(--border)', padding: '9px 0' }}><summary>{item.query_key} · {LABELS[item.experiment] || item.experiment} · {item.query}</summary><div style={{ color: 'var(--danger)', fontSize: '.8rem', marginTop: 6 }}>{item.reason}</div></details>)}</section>}

      {run?.results?.some((item) => item.answer_text || item.failure_reason) && <section className="card"><h2 style={{ fontSize: '1rem', marginTop: 0 }}>Generated answer evaluation</h2><div style={{ color: 'var(--text-secondary)', fontSize: '.8rem', marginBottom: 10 }}>Local LLM judge scores are estimates, not probabilities. Review answer and evidence for high-stakes evaluation.</div>{run.results.filter((item) => item.experiment === 'hybrid_reranked').map((item) => <details key={item.query_key} style={{ borderTop: '1px solid var(--border)', padding: '9px 0' }}><summary>{item.query_key} · faithfulness {fmt(item.faithfulness_score)} · relevance {fmt(item.answer_relevance)}</summary><p>{item.answer_text || item.failure_reason || 'Answer not evaluated.'}</p></details>)}</section>}
    </div>
  </>;
}
