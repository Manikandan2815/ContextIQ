import { useCallback, useEffect, useState, type ChangeEvent, type FormEvent } from 'react';
import { getDocuments, ingestDocument, type DocumentInfo } from '../api/client';

export function UploadPage() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  // Changing the key clears the native file input after a successful upload.
  const [inputKey, setInputKey] = useState(0);

  const loadDocuments = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getDocuments();
      setDocuments(data.documents);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load documents');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    setSelectedFile(event.target.files?.[0] ?? null);
    setUploadMessage(null);
    setUploadError(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setUploadMessage(null);
    setUploadError(null);

    if (!selectedFile) {
      setUploadError('Choose a PDF or TXT file first.');
      return;
    }

    setUploading(true);
    try {
      const result = await ingestDocument(selectedFile);
      setUploadMessage(
        `Uploaded ${result.file_name}: ${result.pages} page(s), ${result.chunk_count} chunk(s).`,
      );
      setSelectedFile(null);
      setInputKey((value) => value + 1);
      await loadDocuments();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  return (
    <section className="page">
      <div className="page-heading">
        <h2>Upload documents</h2>
        <p>Add a PDF or TXT file to the corpus. The backend rebuilds the search index.</p>
      </div>

      <form className="card upload-form" onSubmit={handleSubmit}>
        <label className="field-label" htmlFor="document-file">Choose a file</label>
        <div className="upload-row">
          <input
            key={inputKey}
            id="document-file"
            className="field-input"
            type="file"
            accept=".pdf,.txt"
            onChange={handleFileChange}
          />
          <button className="btn-primary" type="submit" disabled={uploading}>
            {uploading ? 'Uploading & indexing...' : 'Upload'}
          </button>
        </div>
      </form>

      {uploadMessage && <p className="notice success">{uploadMessage}</p>}
      {uploadError && <p className="notice error">{uploadError}</p>}

      <div className="card">
        <div className="card-header">
          <h3>Documents in the index</h3>
          <button
            className="btn-secondary"
            type="button"
            onClick={() => void loadDocuments()}
            disabled={loading}
          >
            Refresh
          </button>
        </div>

        {loading && <p className="status-text">Loading documents...</p>}
        {error && <p className="notice error">{error}</p>}
        {!loading && !error && documents.length === 0 && (
          <p className="status-text">No documents found.</p>
        )}
        {!loading && !error && documents.length > 0 && (
          <table className="table">
            <thead>
              <tr>
                <th>File</th>
                <th>Chunks</th>
              </tr>
            </thead>
            <tbody>
              {documents.map((document) => (
                <tr key={document.file_name}>
                  <td>{document.file_name}</td>
                  <td className="mono">{document.chunk_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
