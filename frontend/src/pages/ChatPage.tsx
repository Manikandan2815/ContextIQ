import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import {
  queryDocuments,
  type QueryResponse,
  type RetrievedChunk,
} from '../api/client';
import {
  ChevronIcon,
  CheckIcon,
  CloseIcon,
  CopyIcon,
  FileIcon,
  RefreshIcon,
  UploadIcon,
} from '../components/Icons';
import { useDocuments } from '../hooks/useDocuments';
import {
  formatMs,
  formatScore,
  isSupportedFile,
  plural,
} from '../utils/files';

interface ChatEntry {
  id: number;
  question: string;
  response: QueryResponse;
}

interface CopyState {
  id: number;
  ok: boolean;
}

const EXAMPLE_QUERIES = [
  'What is retrieval-augmented generation?',
  'How does vector search work?',
  'What is chunk overlap?',
  'When should I use reranking?',
];

/** Copy text with a small fallback for browsers without the Clipboard API. */
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.select();
    const copied = document.execCommand('copy');
    document.body.removeChild(textarea);
    return copied;
  }
}

/** Prefer the full retrieved list; fall back to used citations for older APIs. */
function getRetrievedChunks(response: QueryResponse): RetrievedChunk[] {
  if (response.retrieved_chunks && response.retrieved_chunks.length > 0) {
    return response.retrieved_chunks;
  }
  return response.citations.map((citation, index) => ({
    number: citation.number,
    rank: index + 1,
    chunk_id: `${citation.file_name}_p${citation.page}`,
    file_name: citation.file_name,
    page: citation.page,
    similarity_score: null,
    chunk_text: citation.chunk_text,
  }));
}

export function ChatPage() {
  const { documents, loading: documentsLoading, error: documentsError, refresh, upload } =
    useDocuments();

  const [question, setQuestion] = useState('');
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const [activeEntryId, setActiveEntryId] = useState<number | null>(null);
  const [activeCitation, setActiveCitation] = useState<{ entryId: number; number: number } | null>(
    null,
  );
  const [openChunks, setOpenChunks] = useState<Record<string, boolean>>({});
  const [contextOpen, setContextOpen] = useState<boolean>(
    () => !window.matchMedia('(max-width: 900px)').matches,
  );
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [copyState, setCopyState] = useState<CopyState | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const nextId = useRef(1);
  const copyTimer = useRef<number | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const conversationRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    return () => {
      if (copyTimer.current !== null) {
        window.clearTimeout(copyTimer.current);
      }
    };
  }, []);

  // Keep the desktop context panel open when leaving the narrow layout.
  useEffect(() => {
    const media = window.matchMedia('(max-width: 900px)');
    const handleChange = () => {
      if (!media.matches) {
        setContextOpen(true);
      }
    };
    media.addEventListener('change', handleChange);
    return () => media.removeEventListener('change', handleChange);
  }, []);

  // Scroll the conversation pane to the newest question or answer.
  useEffect(() => {
    const pane = conversationRef.current;
    if (pane) {
      pane.scrollTop = pane.scrollHeight;
    }
  }, [entries.length, asking]);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (asking) {
      return;
    }

    const trimmedQuestion = question.trim();
    if (!trimmedQuestion) {
      setAskError('Type a question first.');
      return;
    }

    setAsking(true);
    setAskError(null);
    try {
      const response = await queryDocuments(trimmedQuestion);
      const entry: ChatEntry = {
        id: nextId.current,
        question: trimmedQuestion,
        response,
      };
      nextId.current += 1;
      // Keep the five newest questions and answers in memory, like before.
      setEntries((previous) => [...previous, entry].slice(-5));
      setActiveEntryId(entry.id);
      // The newest answer becomes the active context; older citations are cleared.
      setActiveCitation(null);
      setOpenChunks({});
      setQuestion('');
      setCopyState(null);
    } catch (err) {
      setAskError(err instanceof Error ? err.message : 'Could not answer the question. Try again.');
    } finally {
      setAsking(false);
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (!asking) {
        event.currentTarget.form?.requestSubmit();
      }
    }
  };

  const chooseExample = (example: string) => {
    setQuestion(example);
    setAskError(null);
    textareaRef.current?.focus();
  };

  const selectCitation = (entryId: number, number: number) => {
    setActiveEntryId(entryId);
    setActiveCitation({ entryId, number });
    setOpenChunks((previous) => ({ ...previous, [`${entryId}-${number}`]: true }));
    setContextOpen(true);
  };

  const handleCopy = async (entryId: number, answer: string) => {
    if (copyTimer.current !== null) {
      window.clearTimeout(copyTimer.current);
    }
    const ok = await copyText(answer);
    setCopyState({ id: entryId, ok });
    copyTimer.current = window.setTimeout(() => setCopyState(null), 2000);
  };

  const chooseFile = (file: File): boolean => {
    setUploadMessage(null);
    setUploadError(null);
    if (!isSupportedFile(file)) {
      setSelectedFile(null);
      setUploadError('Only PDF and TXT files are supported.');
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
    if (!uploading) {
      if (event.dataTransfer) {
        event.dataTransfer.dropEffect = 'copy';
      }
      setIsDragging(true);
    }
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

  const clearSelectedFile = () => {
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleUpload = async () => {
    if (uploading) {
      return;
    }
    if (!selectedFile) {
      setUploadError('Choose or drop a PDF or TXT file first.');
      return;
    }
    if (!isSupportedFile(selectedFile)) {
      setUploadError('Only PDF and TXT files are supported.');
      return;
    }

    setUploading(true);
    setUploadError(null);
    setUploadMessage(null);
    try {
      const result = await upload(selectedFile);
      setUploadMessage(
        `${result.file_name} indexed · ${plural(result.chunk_count, 'chunk')}`,
      );
      clearSelectedFile();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed. Try again.');
    } finally {
      setUploading(false);
    }
  };

  const activeEntry =
    entries.find((entry) => entry.id === activeEntryId) ?? entries[entries.length - 1] ?? null;
  const activeChunks = activeEntry ? getRetrievedChunks(activeEntry.response) : [];
  const citedNumbers = new Set(
    activeEntry ? activeEntry.response.citations.map((citation) => citation.number) : [],
  );

  const renderAnswer = (entry: ChatEntry) => {
    const parts = entry.response.answer.split(/(\[\d+\])/g);
    return parts.map((part, index) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (!match) {
        return <span key={index}>{part}</span>;
      }
      const number = Number(match[1]);
      const isActive =
        activeCitation?.entryId === entry.id && activeCitation.number === number;
      return (
        <button
          key={index}
          type="button"
          className={`citation-ref mono${isActive ? ' is-active' : ''}`}
          onClick={() => selectCitation(entry.id, number)}
          aria-label={`Show source ${number} in retrieved context`}
        >
          {part}
        </button>
      );
    });
  };

  return (
    <div className="chat-layout">
      <aside className="chat-sidebar" aria-label="Documents and upload">
        <div className="sidebar-header">
          <span className="panel-title">Documents</span>
          <button
            type="button"
            className="icon-btn"
            onClick={() => void refresh()}
            disabled={documentsLoading}
            aria-label="Refresh documents"
            title="Refresh documents"
          >
            <RefreshIcon size={13} />
          </button>
        </div>

        <div
          className={`dropzone${isDragging ? ' is-dragging' : ''}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            id="chat-file-input"
            className="dropzone-input"
            type="file"
            accept=".pdf,.txt"
            onChange={handleFileChange}
            disabled={uploading}
            aria-label="Upload a PDF or TXT document"
          />
          <UploadIcon size={15} className="dropzone-icon" />
          <span className="dropzone-title">Upload document</span>
          <span className="dropzone-hint mono">Drop PDF/TXT or browse</span>
        </div>

        {selectedFile && (
          <div className="selected-file">
            <span className="selected-file-name mono" title={selectedFile.name}>
              {selectedFile.name}
            </span>
            <div className="selected-file-actions">
              <button
                type="button"
                className="btn btn-primary btn-small"
                onClick={() => void handleUpload()}
                disabled={uploading}
              >
                {uploading ? 'Uploading...' : 'Upload'}
              </button>
              <button
                type="button"
                className="icon-btn"
                onClick={clearSelectedFile}
                disabled={uploading}
                aria-label="Clear selected file"
                title="Clear selected file"
              >
                <CloseIcon size={12} />
              </button>
            </div>
          </div>
        )}

        {uploading && (
          <p className="sidebar-status" role="status">
            Uploading and indexing...
          </p>
        )}
        {uploadMessage && (
          <p className="sidebar-status" role="status">
            {uploadMessage}
          </p>
        )}
        {uploadError && (
          <p className="sidebar-error" role="alert">
            {uploadError}
          </p>
        )}

        <div className="doc-list-wrap">
          {documentsLoading && documents.length === 0 && (
            <div className="skeleton-list" aria-label="Loading documents" role="status">
              <span className="skeleton-line" />
              <span className="skeleton-line" />
              <span className="skeleton-line" />
            </div>
          )}

          {documentsError && documents.length === 0 && (
            <div className="sidebar-error" role="alert">
              <p>{documentsError}</p>
              <button
                type="button"
                className="link-button"
                onClick={() => void refresh()}
              >
                Retry
              </button>
            </div>
          )}

          {!documentsLoading && !documentsError && documents.length === 0 && (
            <p className="panel-empty">No documents indexed yet.</p>
          )}

          {documents.length > 0 && (
            <ul className="doc-list">
              {documents.map((document) => (
                <li className="doc-row" key={document.file_name}>
                  <FileIcon size={13} className="doc-icon" />
                  <div className="doc-row-text">
                    <span className="doc-name mono" title={document.file_name}>
                      {document.file_name}
                    </span>
                    <span className="doc-meta mono">
                      {plural(document.chunk_count, 'chunk')}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </aside>

      <section className="chat-center" aria-label="Conversation">
        <div className="conversation" ref={conversationRef}>
          {entries.length === 0 && !asking && (
            <div className="conversation-empty">
              <p className="empty-title">Ask a question about the indexed documents.</p>
              <p className="muted">
                Answers include citation markers. Click a marker to highlight its chunk in the
                retrieved context panel.
              </p>
            </div>
          )}

          {entries.map((entry) => {
            const isCopied = copyState?.id === entry.id && copyState.ok;
            const copyFailed = copyState?.id === entry.id && !copyState.ok;
            const { response } = entry;
            const model = response.model ?? 'n/a';
            const topK = response.top_k ?? 'n/a';

            return (
              <article className="chat-turn" key={entry.id}>
                <div className="turn-question">
                  <span className="role-tag mono">Q</span>
                  <p>{entry.question}</p>
                </div>

                <div className="turn-answer">
                  <div className="answer-header">
                    <div className="answer-heading">
                      <span className="role-tag mono">A</span>
                      <span
                        className={`badge ${response.grounded ? 'badge-grounded' : 'badge-neutral'}`}
                      >
                        {response.grounded ? 'Grounded' : 'Not found in documents'}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn btn-ghost btn-small copy-btn"
                      onClick={() => void handleCopy(entry.id, response.answer)}
                    >
                      {isCopied ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                      <span>{isCopied ? 'Copied' : copyFailed ? 'Copy failed' : 'Copy'}</span>
                    </button>
                  </div>

                  <p className="answer-text">{renderAnswer(entry)}</p>

                  <p className="answer-meta mono">
                    <span>model {model}</span>
                    <span>top_k {topK}</span>
                    <span>retrieval {formatMs(response.retrieval_ms)}</span>
                    <span>generation {formatMs(response.generation_ms)}</span>
                  </p>
                </div>
              </article>
            );
          })}

          {asking && (
            <div className="loading-row" role="status">
              <span className="loading-dot" aria-hidden="true" />
              <span>Retrieving...</span>
            </div>
          )}
        </div>

        <form className="composer" onSubmit={handleSubmit}>
          <label className="sr-only" htmlFor="chat-question">
            Ask a question
          </label>
          <textarea
            ref={textareaRef}
            id="chat-question"
            className="composer-input"
            rows={2}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask something about the indexed documents..."
          />
          <div className="composer-actions">
            <div className="example-queries">
              <span className="example-label">Examples:</span>
              {EXAMPLE_QUERIES.map((example) => (
                <button
                  key={example}
                  type="button"
                  className="link-button example-link"
                  onClick={() => chooseExample(example)}
                >
                  {example}
                </button>
              ))}
            </div>
            <div className="composer-send">
              <span className="hint mono">Ctrl+Enter</span>
              <button type="submit" className="btn btn-primary" disabled={asking}>
                {asking ? 'Retrieving...' : 'Send'}
              </button>
            </div>
          </div>
          {askError && (
            <p className="inline-error" role="alert">
              {askError}
            </p>
          )}
        </form>
      </section>

      <aside className="context-aside" aria-label="Retrieved context">
        <details
          className="context-panel"
          open={contextOpen}
          onToggle={(event) => {
            const { open } = event.currentTarget;
            if (open !== contextOpen) {
              setContextOpen(open);
            }
          }}
        >
          <summary className="context-panel-head">
            <span className="panel-title">Retrieved context</span>
            {activeEntry && (
              <span className="context-count mono">{activeChunks.length} chunks</span>
            )}
            <ChevronIcon size={14} className="context-panel-chevron" />
          </summary>

          <div className="context-body">
            {!activeEntry && (
              <p className="panel-empty">Ask a question to inspect the retrieved chunks.</p>
            )}

            {activeEntry && activeChunks.length === 0 && (
              <p className="panel-empty">No chunks were retrieved for this answer.</p>
            )}

            {activeEntry && activeChunks.length > 0 && (
              <ol className="context-list">
                {activeChunks.map((chunk) => {
                  const key = `${activeEntry.id}-${chunk.number}`;
                  const cited = citedNumbers.has(chunk.number);
                  const isActive =
                    activeEntry.id === activeEntryId &&
                    activeCitation?.entryId === activeEntry.id &&
                    activeCitation.number === chunk.number;
                  const isOpen = Boolean(openChunks[key]);

                  return (
                    <li
                      key={chunk.number}
                      className={`context-item${cited ? ' is-cited' : ''}${isActive ? ' is-active' : ''}`}
                    >
                      <details
                        open={isOpen}
                        onToggle={(event) => {
                          const { open } = event.currentTarget;
                          setOpenChunks((previous) =>
                            previous[key] === open ? previous : { ...previous, [key]: open },
                          );
                        }}
                      >
                        <summary className="context-summary">
                          <span className="context-topline">
                            <span className="context-index mono">[{chunk.number}]</span>
                            <span className="context-file mono" title={chunk.file_name}>
                              {chunk.file_name}
                            </span>
                            {cited && <span className="context-tag">cited</span>}
                            <ChevronIcon size={13} className="chevron" />
                          </span>
                          <span className="context-meta mono">
                            <span>p. {chunk.page ?? 'n/a'}</span>
                            <span>rank {chunk.rank}</span>
                            <span>score {formatScore(chunk.similarity_score)}</span>
                          </span>
                        </summary>
                        <div className="context-detail">
                          <div className="context-id mono">{chunk.chunk_id}</div>
                          <pre className="chunk-text mono">{chunk.chunk_text}</pre>
                        </div>
                      </details>
                    </li>
                  );
                })}
              </ol>
            )}
          </div>
        </details>
      </aside>
    </div>
  );
}
