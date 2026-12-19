import { useRef, useState } from 'react';
import { FolderOpen, UploadCloud } from 'lucide-react';

const ACCEPTED_EXT = ['.pdf', '.docx', '.txt', '.csv'];

export default function UploadDropzone({
  onUpload,
  uploading,
  uploadProgress = 0,
  activeFilename = '',
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (fileList) => {
    const files = Array.from(fileList || []);
    if (files.length && onUpload) {
      onUpload(files);
    }
  };

  return (
    <div
      className={`dropzone${dragging ? ' dragging' : ''}`}
      onClick={() => !uploading && inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!uploading) handleFiles(e.dataTransfer.files);
      }}
      role="button"
      tabIndex={0}
      aria-label="Document upload dropzone"
      onKeyDown={(e) => {
        if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
          inputRef.current?.click();
        }
      }}
    >
      <input
        ref={inputRef}
        data-testid="file-upload-input"
        type="file"
        accept={ACCEPTED_EXT.join(',')}
        multiple
        style={{ display: 'none' }}
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = '';
        }}
      />
      <UploadCloud size={32} color="#4f8cff" style={{ marginBottom: 8 }} />
      <div style={{ fontWeight: 600 }}>
        {uploading
          ? `Uploading ${activeFilename || 'document'}... (${uploadProgress}%)`
          : 'Drag & drop documents here'}
      </div>
      <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 4 }}>
        Supported formats: PDF (PyMuPDF), DOCX (python-docx), TXT, CSV (Pandas)
      </div>

      {!uploading ? (
        <div style={{ marginTop: 12 }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={(e) => {
              e.stopPropagation();
              inputRef.current?.click();
            }}
          >
            <FolderOpen size={15} /> Browse Files
          </button>
        </div>
      ) : (
        <div style={{ maxWidth: 360, margin: '14px auto 0' }}>
          <div
            style={{
              height: 8,
              borderRadius: 999,
              background: 'var(--bg-input)',
              border: '1px solid var(--border)',
              overflow: 'hidden',
            }}
            role="progressbar"
            aria-valuenow={uploadProgress}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div
              style={{
                width: `${uploadProgress}%`,
                height: '100%',
                background: 'var(--accent)',
                transition: 'width 0.15s ease',
              }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
