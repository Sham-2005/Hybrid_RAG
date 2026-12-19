import { useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, FileText } from 'lucide-react';
import UploadDropzone from '../components/documents/UploadDropzone';
import { uploadDocument } from '../api/documentsApi';

export default function UploadPage() {
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [filename, setFilename] = useState('');
  const [error, setError] = useState('');
  const [done, setDone] = useState([]);
  async function upload(files) {
    setError(''); setUploading(true);
    for (const file of files) {
      setFilename(file.name); setProgress(0);
      try { const result = await uploadDocument(file, setProgress); setDone((prev) => [...prev, result.document]); }
      catch (e) { setError(`${file.name}: ${e.message}`); }
    }
    setUploading(false); setFilename(''); setProgress(0);
  }
  return <><header className="page-header"><div><div className="page-kicker">KNOWLEDGE BASE</div><h1>Upload documents</h1><div className="page-subtitle">Add files to your local searchable library.</div></div><Link className="btn" to="/documents">Manage library <FileText size={15} /></Link></header><div className="page-content upload-page">
    {error && <div className="alert-error">{error}</div>}
    <div className="upload-intro"><div className="page-kicker">SUPPORTED FORMATS</div><h2>Bring your source material</h2><p>PDF, Word documents, plain text, and CSV files. Files are checked before they are saved and indexed.</p></div>
    <UploadDropzone onUpload={upload} uploading={uploading} uploadProgress={progress} activeFilename={filename} />
    {done.length > 0 && <section className="card"><h2>Upload queue</h2>{done.map((doc) => <div className="upload-complete" key={doc.uuid}><CheckCircle2 size={17} /><span>{doc.filename}</span><span className="badge badge-warning">{doc.status}</span></div>)}<p className="page-subtitle">Extraction and embedding run in the backend. Track progress in <Link to="/documents">Document management</Link>.</p></section>}
  </div></>;
}
