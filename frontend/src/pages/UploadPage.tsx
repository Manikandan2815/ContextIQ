import {
  useCallback,
  useEffect,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from 'react';
import {
  getDocuments,
  ingestDocument,
  type DocumentInfo,
  type IngestResponse,
} from '../api/client';

const ALLOWED_EXTENSIONS = ['.pdf', '.txt'];

/** Only accept files that end in .pdf or .txt (case-insensitive). */
function isSupportedFile(file: File): boolean {
  const name = file.name.toLowerCase();
  return ALLOWED_EXTENSIONS.some((extension) => name.endsWith(extension));
}

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? '' : 's'}`;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fileBadge(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot > 0 ? name.slice(dot + 1, dot + 5).toUpperCase() : 'FILE';
}

export function UploadPage() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<IngestResponse | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  // Changing the key clears the native file input after a successful upload.
  const [inputKey, setInputKey] = useState(0);

  const fetchDocuments = useCallback(async () => {
    try {
      const data = await getDocuments();
      setDocuments(data.documents);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load documents');
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshDocuments = useCallback(async () => {
    setLoading(true);
    setError(null);
    await fetchDocuments();
  }, [fetchDocuments]);

  useEffect(() => {
    void fetchDocuments();
  }, [fetchDocuments]);

  const chooseFile = (file: File): boolean => {
    setUploadResult(null);
    setUploadError(null);
    if (!isSupportedFile(file)) {
      setSelectedFile(null);
      setUploadError('Only PDF and TXT files are supported. Please choose another file.');
      return false;
    }
    setSelectedFile(file);
    return true;
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    if (!chooseFile(file)) {
      event.target.value = '';
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (uploading) {
      return;
    }
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = 'copy';
    }
    setIsDragging(true);
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setIsDragging(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (uploading) {
      return;
    }
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      chooseFile(file);
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (uploading) {
      return;
    }
    setUploadResult(null);
    setUploadError(null);

    if (!selectedFile) {
      setUploadError('Choose or drop a PDF or TXT file first.');
      return;
    }
    if (!isSupportedFile(selectedFile)) {
      setUploadError('Only PDF and TXT files are supported. Please choose another file.');
      return;
    }

    setUploading(true);
    try {
      const result = await ingestDocument(selectedFile);
      setUploadResult(result);
      setSelectedFile(null);
      setInputKey((value) => value + 1);
      await refreshDocuments();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed. Please try again.');
    } finally {
      setUploading(false);
    }
  };

  return (
    <section className="page">
      <div className="page-heading">
        <h2>Upload documents</h2>
        <p>Add a PDF or TXT file to the corpus. The backend saves it and rebuilds the search index.</p>
      </div>

      <form className="card upload-form" onSubmit={handleSubmit}>
        <div className="card-header">
          <h3>Add a document</h3>
          <span className="field-hint">PDF or TXT only</span>
        </div>

        <div
          className={`dropzone${isDragging ? ' is-dragging' : ''}${uploading ? ' is-uploading' : ''}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <p className="dropzone-title">
            {isDragging ? 'Drop the file here' : 'Drag and drop a PDF or TXT here'}
          </p>
          <p className="status-text">or choose a file from your device</p>
          <label className="sr-only" htmlFor="document-file">Choose a PDF or TXT file</label>
          <input
            key={inputKey}
            id="document-file"
            className="file-input"
            type="file"
            accept=".pdf,.txt"
            onChange={handleFileChange}
            disabled={uploading}
          />
          {selectedFile && (
            <div className="selected-file">
              <span>Selected:</span>
              <strong className="selected-file-name">{selectedFile.name}</strong>
              <span>{formatFileSize(selectedFile.size)}</span>
            </div>
          )}
        </div>

        <div className="form-actions">
          <p className="field-hint">The search index is rebuilt after each upload.</p>
          <button className="btn-primary" type="submit" disabled={uploading}>
            {uploading ? 'Indexing...' : 'Upload and index'}
          </button>
        </div>

        {uploading && (
          <div className="upload-progress" role="status" aria-live="polite">
            <div className="progress-track" aria-hidden="true">
              <span className="progress-bar" />
            </div>
            <span><strong>Indexing...</strong> Uploading the file and rebuilding the search index.</span>
          </div>
        )}
      </form>

      {uploadResult && (
        <p className="notice success" role="status">
          <strong>{uploadResult.file_name} indexed.</strong>{' '}
          New chunk count: <strong>{uploadResult.chunk_count}</strong>{' '}
          ({plural(uploadResult.pages, 'page')}).
        </p>
      )}
      {uploadError && <p className="notice error" role="alert">{uploadError}</p>}

      <div className="card">
        <div className="card-header">
          <div>
            <h3>Indexed documents</h3>
            {!loading && !error && (
              <p className="status-text">{plural(documents.length, 'document')} in the index</p>
            )}
          </div>
          <button
            className="btn-secondary"
            type="button"
            onClick={() => void refreshDocuments()}
            disabled={loading}
          >
            {loading ? 'Loading...' : 'Refresh'}
          </button>
        </div>

        {loading && (
          <div className="loading-state" role="status">
            <span className="spinner" aria-hidden="true" />
            <span>Loading documents...</span>
          </div>
        )}
        {error && <p className="notice error" role="alert">{error}</p>}
        {!loading && !error && documents.length === 0 && (
          <p className="status-text">No documents yet. Upload a PDF or TXT file to get started.</p>
        )}
        {!loading && !error && documents.length > 0 && (
          <ul className="document-list">
            {documents.map((document) => (
              <li className="document-card" key={document.file_name}>
                <span className="document-icon" aria-hidden="true">
                  {fileBadge(document.file_name)}
                </span>
                <span className="document-name">{document.file_name}</span>
                <span className="document-chunks">
                  {plural(document.chunk_count, 'chunk')}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
