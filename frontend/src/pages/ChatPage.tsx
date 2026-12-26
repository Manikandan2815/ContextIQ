import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { queryDocuments, type QueryResponse } from '../api/client';

interface ChatEntry {
  id: number;
  question: string;
  response: QueryResponse;
}

interface CopyState {
  id: number;
  ok: boolean;
}

// Generic prompts only; they are not tied to any uploaded document.
const EXAMPLE_QUESTIONS = [
  'What is inheritance in Python?',
  'What is an abstract data type?',
  'What is retrieval-augmented generation?',
  'What is a data warehouse?',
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

export function ChatPage() {
  const [question, setQuestion] = useState('');
  const [history, setHistory] = useState<ChatEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copyState, setCopyState] = useState<CopyState | null>(null);
  const nextId = useRef(1);
  const copyTimer = useRef<number | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Clear the copy confirmation timer if the page unmounts.
  useEffect(() => {
    return () => {
      if (copyTimer.current !== null) {
        window.clearTimeout(copyTimer.current);
      }
    };
  }, []);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (loading) {
      return;
    }

    const trimmedQuestion = question.trim();
    if (!trimmedQuestion) {
      setError('Type a question or choose an example first.');
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const response = await queryDocuments(trimmedQuestion);
      const entry: ChatEntry = {
        id: nextId.current,
        question: trimmedQuestion,
        response,
      };
      nextId.current += 1;
      // Keep only the five newest questions and answers in memory.
      setHistory((previous) => [entry, ...previous].slice(0, 5));
      setQuestion('');
      setCopyState(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Something went wrong while answering. Please try again.',
      );
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (!loading) {
        event.currentTarget.form?.requestSubmit();
      }
    }
  };

  const chooseExample = (example: string) => {
    setQuestion(example);
    setError(null);
    textareaRef.current?.focus();
  };

  const handleCopy = async (entryId: number, answer: string) => {
    if (copyTimer.current !== null) {
      window.clearTimeout(copyTimer.current);
    }
    const ok = await copyText(answer);
    setCopyState({ id: entryId, ok });
    copyTimer.current = window.setTimeout(() => setCopyState(null), 2000);
  };

  return (
    <section className="page">
      <div className="page-heading">
        <h2>Ask your documents</h2>
        <p>Retrieves relevant passages and generates a grounded answer with citations.</p>
      </div>

      <form className="card chat-form" onSubmit={handleSubmit}>
        <label className="field-label" htmlFor="question">Question</label>
        <textarea
          ref={textareaRef}
          id="question"
          className="field-input textarea"
          rows={3}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask something about your documents..."
        />

        <div className="example-chips" aria-label="Example questions">
          <span className="example-label">Try an example:</span>
          {EXAMPLE_QUESTIONS.map((example) => (
            <button
              className="chip"
              type="button"
              key={example}
              onClick={() => chooseExample(example)}
            >
              {example}
            </button>
          ))}
        </div>

        <div className="form-actions">
          <span className="field-hint">Ctrl + Enter to ask</span>
          <button className="btn-primary" type="submit" disabled={loading}>
            {loading ? 'Searching...' : 'Ask'}
          </button>
        </div>
      </form>

      {loading && (
        <div className="loading-state" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>Searching documents...</span>
        </div>
      )}

      {error && <p className="notice error" role="alert">{error}</p>}

      {history.length > 0 && (
        <div className="chat-history">
          <div className="history-heading">
            <h3>Recent answers</h3>
            <span className="status-text">Last 5 questions · kept until you refresh</span>
          </div>

          {history.map((entry) => {
            const { response } = entry;
            const isCopied = copyState?.id === entry.id && copyState.ok;
            const copyFailed = copyState?.id === entry.id && !copyState.ok;

            return (
              <article className="card chat-entry" key={entry.id}>
                <p className="chat-question">
                  <span className="question-label">You asked</span>
                  {entry.question}
                </p>

                <div className="answer-header">
                  <div className="answer-title">
                    <h3>Answer</h3>
                    <span
                      className={`badge ${response.grounded ? 'badge-success' : 'badge-warning'}`}
                    >
                      {response.grounded ? 'Grounded' : 'Not found in documents'}
                    </span>
                  </div>
                  <button
                    className="btn-secondary copy-button"
                    type="button"
                    onClick={() => void handleCopy(entry.id, response.answer)}
                  >
                    {isCopied ? 'Copied' : copyFailed ? 'Copy failed' : 'Copy answer'}
                  </button>
                </div>

                <p className="answer-text">{response.answer}</p>

                <h4 className="section-title">Citations</h4>
                {response.citations.length === 0 ? (
                  <p className="status-text">No citations were returned for this answer.</p>
                ) : (
                  <ul className="citation-list">
                    {response.citations.map((citation, index) => (
                      <li className="citation-item" key={`${entry.id}-${citation.number}-${index}`}>
                        <details>
                          <summary className="citation-summary">
                            <span className="citation-index">[{citation.number}]</span>
                            <span className="citation-source">
                              <strong>{citation.file_name}</strong>
                              <span className="citation-page">Page {citation.page}</span>
                            </span>
                            <span className="citation-toggle">
                              <span className="when-closed">Show chunk</span>
                              <span className="when-open">Hide chunk</span>
                            </span>
                          </summary>
                          <p className="citation-text">{citation.chunk_text}</p>
                        </details>
                      </li>
                    ))}
                  </ul>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
