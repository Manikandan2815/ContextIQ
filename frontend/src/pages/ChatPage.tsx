import { useState, type FormEvent } from 'react';
import { queryDocuments, type QueryResponse } from '../api/client';

/** Collapse whitespace and trim citation text to a short preview. */
function shortText(text: string, limit = 200): string {
  const singleLine = text.replace(/\s+/g, ' ').trim();
  return singleLine.length > limit ? `${singleLine.slice(0, limit)}...` : singleLine;
}

export function ChatPage() {
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion) {
      setError('Please enter a question.');
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const response = await queryDocuments(trimmedQuestion);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query failed');
    } finally {
      setLoading(false);
    }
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
          id="question"
          className="field-input textarea"
          rows={3}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask something about your documents..."
        />
        <button className="btn-primary" type="submit" disabled={loading}>
          {loading ? 'Thinking...' : 'Ask'}
        </button>
      </form>

      {loading && <p className="status-text">Retrieving context and generating an answer...</p>}
      {error && <p className="notice error">{error}</p>}

      {result && (
        <div className="card result-card">
          <div className="answer-header">
            <h3>Answer</h3>
            <span className={`badge ${result.grounded ? 'badge-success' : 'badge-neutral'}`}>
              {result.grounded ? 'Grounded' : 'Not grounded'}
            </span>
          </div>
          <p className="answer-text">{result.answer}</p>

          <h4 className="section-title">Citations</h4>
          {result.citations.length === 0 ? (
            <p className="status-text">No citations used in this answer.</p>
          ) : (
            <ul className="citation-list">
              {result.citations.map((citation) => (
                <li className="citation-item" key={citation.number}>
                  <div className="citation-meta">
                    <strong>[{citation.number}]</strong> {citation.file_name} · Page {citation.page}
                  </div>
                  <p className="citation-text">{shortText(citation.chunk_text)}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
