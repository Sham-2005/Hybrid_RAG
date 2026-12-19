import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import App from './App';
import ChunkViewerModal from './components/documents/ChunkViewerModal';
import UploadDropzone from './components/documents/UploadDropzone';
import DocumentsPage from './pages/DocumentsPage';

describe('Retrievo AI Frontend', () => {
  it('renders navigation sidebar and landing page', () => {
    render(<App />);
    expect(screen.getByText('Retrievo AI')).toBeInTheDocument();
    expect(screen.getByText(/Find the answer/i)).toBeInTheDocument();
    expect(screen.getByText('Documents')).toBeInTheDocument();
    expect(screen.getByText('Hybrid Search')).toBeInTheDocument();
    expect(screen.getByText('Chat Q&A')).toBeInTheDocument();
    expect(screen.getByText('Evaluation')).toBeInTheDocument();
  });

  it('renders document management table with format, size, date, chunk/embedding status, and delete option', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve({
          ok: true,
          status: 200,
          headers: new Headers({ 'content-type': 'application/json' }),
          json: () =>
            Promise.resolve({
              items: [
                {
                  id: 1,
                  uuid: 'doc-uuid-1234',
                  filename: 'architecture.pdf',
                  file_type: 'pdf',
                  mime_type: 'application/pdf',
                  file_size_bytes: 2048,
                  status: 'processed',
                  page_count: 3,
                  word_count: 420,
                  character_count: 2500,
                  segment_count: 3,
                  chunk_count: 4,
                  embedded_chunk_count: 4,
                  embedding_status: 'completed',
                  created_at: '2026-12-09 18:00:00',
                  updated_at: '2026-12-09 18:00:01',
                },
              ],
              total: 1,
              limit: 100,
              offset: 0,
            }),
        })
      )
    );

    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>
    );

    expect(screen.getByText('Drag & drop documents here')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Browse Files/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('architecture.pdf')).toBeInTheDocument();
    });

    expect(screen.getByText('pdf')).toBeInTheDocument();
    expect(screen.getByText('2.0 KB')).toBeInTheDocument();
    expect(screen.getByText('processed')).toBeInTheDocument();
    expect(screen.getByText('emb: completed')).toBeInTheDocument();
    expect(screen.getByText('2026-12-09 18:00:00')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Delete architecture.pdf' })).toBeInTheDocument();
  });

  it('renders upload progress bar during active upload', () => {
    render(
      <UploadDropzone
        uploading={true}
        uploadProgress={65}
        activeFilename="report.docx"
        onUpload={() => {}}
      />
    );
    expect(screen.getByText('Uploading report.docx... (65%)')).toBeInTheDocument();
    const progress = screen.getByRole('progressbar');
    expect(progress).toHaveAttribute('aria-valuenow', '65');
  });

  it('renders chunks and embedding vector preview inside ChunkViewerModal', () => {
    render(
      <ChunkViewerModal
        doc={{
          filename: 'notes.txt',
          file_type: 'txt',
          word_count: 12,
          character_count: 72,
          page_count: null,
        }}
        segments={[]}
        chunks={[
          {
            id: 1,
            chunk_id: 'chunk-abc',
            chunk_index: 0,
            page_number: null,
            section_label: 'Overview',
            token_count: 12,
            chunk_content: 'Retrievo AI embeds chunks locally.',
            embedding_status: 'completed',
            embedding_dim: 384,
            embedding_norm: 1.0,
            embedding_preview: [0.0123, -0.0456],
          },
        ]}
        loading={false}
        onClose={() => {}}
      />
    );
    expect(screen.getByText('notes.txt')).toBeInTheDocument();
    expect(screen.getByText('Retrievo AI embeds chunks locally.')).toBeInTheDocument();
    expect(screen.getByText(/Vector preview:/i)).toBeInTheDocument();
  });
});
