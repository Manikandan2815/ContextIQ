import { useRef, useState, type ChangeEvent } from 'react';
import { RefreshIcon, UploadIcon } from '../components/Icons';
import { useDocuments } from '../hooks/useDocuments';
import { fileTypeLabel, isSupportedFile, plural } from '../utils/files';

export function DocumentsPage() {
  const { documents, loading, error, refresh, upload } = useDocuments();
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || uploading) {
      return;
    }

    setNotice(null);
    setUploadError(null);
    if (!isSupportedFile(file)) {
      setUploadError('Only PDF and TXT files are supported.');
      return;
    }

    setUploading(true);
    try {
      const result = await upload(file);
      setNotice(
        `${result.file_name} indexed · ${plural(result.chunk_count, 'chunk')} · ${plural(result.pages, 'page')}`,
      );
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed. Try again.');
    } finally {
      setUploading(false);
    }
  };

  return (
    <section className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Documents</h1>
          <p className="page-subtitle">
            Indexed files and chunk counts.{' '}
            {!loading && !error && (
              <span className="mono">{plural(documents.length, 'document')}</span>
            )}
          </p>
        </div>

        <div className="page-actions">
          <input
            ref={fileInputRef}
            className="sr-only"
            type="file"
            accept=".pdf,.txt"
            onChange={(event) => void handleFileChange(event)}
            tabIndex={-1}
            aria-hidden="true"
          />
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void refresh()}
            disabled={loading}
          >
            <RefreshIcon size={13} />
            <span>{loading ? 'Refreshing...' : 'Refresh'}</span>
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
          >
            <UploadIcon size={14} />
            <span>{uploading ? 'Uploading...' : 'Upload'}</span>
          </button>
        </div>
      </div>

      {uploading && (
        <p className="notice" role="status">
          Uploading and indexing... The search index is rebuilt after each upload.
        </p>
      )}
      {notice && (
        <p className="notice" role="status">
          {notice}
        </p>
      )}
      {uploadError && (
        <p className="notice notice-error" role="alert">
          {uploadError}
        </p>
      )}

      <div className="table-panel">
        {loading && documents.length === 0 && (
          <p className="panel-message" role="status">
            Loading documents...
          </p>
        )}

        {error && documents.length === 0 && (
          <div className="panel-message" role="alert">
            <p>{error}</p>
            <button
              type="button"
              className="btn btn-secondary btn-small"
              onClick={() => void refresh()}
            >
              Retry
            </button>
          </div>
        )}

        {!loading && !error && documents.length === 0 && (
          <p className="panel-message">
            No documents indexed yet. Upload a PDF or TXT file to get started.
          </p>
        )}

        {documents.length > 0 && (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">File name</th>
                  <th scope="col">Type</th>
                  <th scope="col">Pages</th>
                  <th scope="col">Chunks</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((document) => (
                  <tr key={document.file_name}>
                    <td className="mono cell-file">{document.file_name}</td>
                    <td className="mono">{fileTypeLabel(document.file_name)}</td>
                    <td className="mono">
                      {typeof document.pages === 'number' ? document.pages : 'n/a'}
                    </td>
                    <td className="mono">{document.chunk_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {error && documents.length > 0 && (
        <p className="notice notice-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
