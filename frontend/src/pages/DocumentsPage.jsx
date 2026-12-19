import { useCallback, useEffect, useState } from 'react';
import { Eye, RefreshCw, RotateCw, Trash2 } from 'lucide-react';
import {
  deleteDocument,
  getDocumentChunks,
  getDocumentContent,
  listDocuments,
  reprocessDocument,
  uploadDocument,
} from '../api/documentsApi';
import ChunkViewerModal from '../components/documents/ChunkViewerModal';
import UploadDropzone from '../components/documents/UploadDropzone';

function statusBadgeClass(status) {
  if (status === 'processed' || status === 'completed' || status === 'indexed') return 'badge badge-success';
  if (status === 'failed') return 'badge badge-danger';
  if (status === 'processing' || status === 'pending') return 'badge badge-warning';
  return 'badge badge-info';
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [activeFilename, setActiveFilename] = useState('');
  const [reprocessingId, setReprocessingId] = useState(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [inspectDoc, setInspectDoc] = useState(null);
  const [segments, setSegments] = useState([]);
  const [chunks, setChunks] = useState([]);
  const [contentLoading, setContentLoading] = useState(false);

  const loadDocuments = useCallback(async () => {
    try {
      const res = await listDocuments({ limit: 100 });
      setDocuments(res.items || []);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  useEffect(() => {
    const hasPending = documents.some((d) => d.status === 'pending' || d.status === 'processing');
    if (!hasPending) return undefined;
    const timer = setInterval(loadDocuments, 1200);
    return () => clearInterval(timer);
  }, [documents, loadDocuments]);

  const handleUpload = async (files) => {
    setError('');
    setNotice('');
    setUploading(true);
    try {
      let uploadedCount = 0;
      for (const file of files) {
        setActiveFilename(file.name);
        setUploadProgress(0);
        await uploadDocument(file, (pct) => setUploadProgress(pct));
        uploadedCount += 1;
      }
      setNotice(`Uploaded ${uploadedCount} document(s) and queued extraction, chunking, and embedding.`);
      await loadDocuments();
    } catch (err) {
      setError(err.message);
      await loadDocuments();
    } finally {
      setUploading(false);
      setActiveFilename('');
      setUploadProgress(0);
    }
  };

  const handleReprocess = async (doc) => {
    setError('');
    setNotice('');
    setReprocessingId(doc.id);
    try {
      const res = await reprocessDocument(doc.id, {});
      setNotice(
        `Reprocessed '${doc.filename}': ${res.chunk_count} chunks (${res.reused_from_cache} cached, ${res.newly_embedded} newly embedded).`
      );
      await loadDocuments();
    } catch (err) {
      setError(err.message);
    } finally {
      setReprocessingId(null);
    }
  };

  const handleDelete = async (doc) => {
    setError('');
    setNotice('');
    try {
      await deleteDocument(doc.id);
      setNotice(`Deleted '${doc.filename}' from SQLite and local storage.`);
      await loadDocuments();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleInspectContent = async (doc) => {
    setInspectDoc(doc);
    setContentLoading(true);
    setSegments([]);
    setChunks([]);
    try {
      const [contentRes, chunksRes] = await Promise.all([
        getDocumentContent(doc.id),
        getDocumentChunks(doc.id, { limit: 100, includeEmbeddingPreview: true }),
      ]);
      setInspectDoc(contentRes.document || doc);
      setSegments(contentRes.segments || []);
      setChunks(chunksRes.items || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setContentLoading(false);
    }
  };

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Document Ingestion, Chunking &amp; Embeddings</h1>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Phase 1–2: Extract text, split into 500-token chunks (100 overlap), and persist local MiniLM embeddings
          </div>
        </div>
        <button className="btn btn-secondary" onClick={loadDocuments}>
          <RefreshCw size={15} /> Refresh
        </button>
      </header>

      <div className="page-content" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        {error && <div className="alert-error">{error}</div>}
        {notice && (
          <div
            className="card"
            style={{
              borderColor: 'rgba(34,197,94,0.4)',
              background: 'rgba(34,197,94,0.1)',
              color: '#bbf7d0',
              fontSize: '0.88rem',
            }}
          >
            {notice}
          </div>
        )}

        <UploadDropzone
          onUpload={handleUpload}
          uploading={uploading}
          uploadProgress={uploadProgress}
          activeFilename={activeFilename}
        />

        <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Document</th>
                <th>Format</th>
                <th>Size</th>
                <th>Status</th>
                <th>Chunks &amp; Embeddings</th>
                <th>Upload Date</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {documents.length === 0 ? (
                <tr>
                  <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: 28 }}>
                    No documents uploaded yet. Upload PDF, DOCX, TXT, or CSV files above.
                  </td>
                </tr>
              ) : (
                documents.map((doc) => (
                  <tr key={doc.id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{doc.filename}</div>
                      <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
                        ID: {doc.uuid}
                      </div>
                      {doc.error_message && (
                        <div style={{ fontSize: '0.78rem', color: '#fca5a5', marginTop: 4 }}>
                          {doc.error_message}
                        </div>
                      )}
                    </td>
                    <td style={{ textTransform: 'uppercase' }}>{doc.file_type}</td>
                    <td>{formatBytes(doc.file_size_bytes)}</td>
                    <td>
                      <span className={statusBadgeClass(doc.status)}>
                        {doc.status}
                        {doc.latest_job && (doc.status === 'pending' || doc.status === 'processing')
                          ? ` (${doc.latest_job.progress_pct}%)`
                          : ''}
                      </span>
                    </td>
                    <td style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      <div>
                        {doc.page_count != null ? `${doc.page_count} page(s) • ` : ''}
                        {doc.chunk_count} chunk(s) • {doc.embedded_chunk_count} embedded
                      </div>
                      <div style={{ marginTop: 3 }}>
                        <span className={statusBadgeClass(doc.embedding_status)}>
                          emb: {doc.embedding_status}
                        </span>
                      </div>
                    </td>
                    <td style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                      {doc.created_at}
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <button
                          className="btn btn-secondary"
                          onClick={() => handleInspectContent(doc)}
                          disabled={doc.chunk_count === 0 && doc.segment_count === 0}
                          title="View extracted segments & chunks"
                        >
                          <Eye size={14} /> View
                        </button>
                        <button
                          className="btn btn-secondary"
                          onClick={() => handleReprocess(doc)}
                          disabled={reprocessingId === doc.id || doc.status === 'processing'}
                          title="Reprocess chunks and embeddings"
                        >
                          <RotateCw size={14} /> {reprocessingId === doc.id ? '...' : 'Reprocess'}
                        </button>
                        <button
                          className="btn btn-danger"
                          onClick={() => handleDelete(doc)}
                          title="Delete document"
                          aria-label={`Delete ${doc.filename}`}
                        >
                          <Trash2 size={14} /> Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      <ChunkViewerModal
        doc={inspectDoc}
        segments={segments}
        chunks={chunks}
        loading={contentLoading}
        onClose={() => setInspectDoc(null)}
      />
    </>
  );
}
