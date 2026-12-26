import { useCallback, useEffect, useState } from 'react';
import {
  ApiError,
  getEvaluation,
  type EvaluationResponse,
  type EvaluationResults,
} from '../api/client';

type MetricBlock = 'retrieval' | 'generation';

interface MetricDefinition {
  key: string;
  label: string;
  block: MetricBlock;
}

const METRIC_DEFINITIONS: MetricDefinition[] = [
  { key: 'hit_at_k', label: 'Hit@k', block: 'retrieval' },
  { key: 'recall_at_k', label: 'Recall@k', block: 'retrieval' },
  { key: 'mrr', label: 'MRR', block: 'retrieval' },
  { key: 'faithfulness', label: 'Faithfulness', block: 'generation' },
  { key: 'answer_correctness', label: 'Answer correctness', block: 'generation' },
  { key: 'negative_refusal_accuracy', label: 'Refusal accuracy', block: 'generation' },
];

/** Return a finite numeric metric, or null when it is missing or not numeric. */
function metricValue(
  results: EvaluationResults | undefined,
  key: string,
  block: MetricBlock,
): number | null {
  const blockValues = block === 'retrieval' ? results?.retrieval : results?.generation;
  const value = blockValues?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function EvaluationPage() {
  const [response, setResponse] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchEvaluation = useCallback(async () => {
    try {
      const data = await getEvaluation();
      setResponse(data);
    } catch (err) {
      setResponse(null);
      if (err instanceof ApiError && err.status === 404) {
        setNotFound(true);
      } else {
        setError(err instanceof Error ? err.message : 'Failed to load evaluation results');
      }
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshEvaluation = useCallback(async () => {
    setLoading(true);
    setError(null);
    setNotFound(false);
    await fetchEvaluation();
  }, [fetchEvaluation]);

  useEffect(() => {
    void fetchEvaluation();
  }, [fetchEvaluation]);

  const results = response?.results;
  const config = results?.config ?? {};
  const summaryParts = [
    config.num_examples !== undefined ? `${String(config.num_examples)} examples` : null,
    config.num_answerable !== undefined ? `${String(config.num_answerable)} answerable` : null,
    config.num_unanswerable !== undefined ? `${String(config.num_unanswerable)} unanswerable` : null,
    config.top_k !== undefined ? `top_k ${String(config.top_k)}` : null,
  ].filter((part): part is string => part !== null);

  const metricCards = METRIC_DEFINITIONS.map((metric) => ({
    ...metric,
    value: metricValue(results, metric.key, metric.block),
  }));

  return (
    <section className="page">
      <div className="page-heading">
        <h2>Evaluation</h2>
        <p>Latest saved retrieval and generation metrics from <code>GET /api/evaluation</code>.</p>
      </div>

      {loading && (
        <div className="loading-state" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>Loading evaluation metrics...</span>
        </div>
      )}

      {error && (
        <div className="card empty-state">
          <h3>Could not load evaluation metrics</h3>
          <p className="notice error" role="alert">{error}</p>
          <button className="btn-secondary" type="button" onClick={() => void refreshEvaluation()}>
            Try again
          </button>
        </div>
      )}

      {!loading && notFound && (
        <div className="card empty-state">
          <h3>No evaluation results yet</h3>
          <p>
            The backend could not find <code>evaluation/results/metrics.json</code>.
            Run the evaluation script from the project folder to create it:
          </p>
          <pre className="code-block"><code>{'cd backend\npython run_evaluation.py'}</code></pre>
          <p className="status-text">
            When the script finishes, check this page again to see the saved metrics.
          </p>
          <button className="btn-secondary" type="button" onClick={() => void refreshEvaluation()}>
            Check again
          </button>
        </div>
      )}

      {!loading && !error && !notFound && results && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3>Summary metrics</h3>
              {summaryParts.length > 0 && (
                <p className="status-text">{summaryParts.join(' · ')}</p>
              )}
            </div>
            <button className="btn-secondary" type="button" onClick={() => void refreshEvaluation()}>
              Refresh
            </button>
          </div>

          <ul className="metric-grid">
            {metricCards.map((metric) => {
              const displayValue = metric.value === null ? 'n/a' : metric.value.toFixed(4);
              // Clamp the CSS bar to 0-1 while keeping the original numeric label.
              const barWidth = metric.value === null
                ? 0
                : Math.min(100, Math.max(0, metric.value * 100));

              return (
                <li
                  className={`metric-card${metric.value === null ? ' is-missing' : ''}`}
                  key={metric.key}
                >
                  <span className="metric-label">{metric.label}</span>
                  <span className="metric-value">{displayValue}</span>
                  <div className="metric-track" aria-hidden="true">
                    {metric.value !== null && (
                      <span className="metric-fill" style={{ width: `${barWidth}%` }} />
                    )}
                  </div>
                  <div className="metric-scale" aria-hidden="true">
                    <span>0</span>
                    <span>1</span>
                  </div>
                </li>
              );
            })}
          </ul>

          {!results.generation && (
            <p className="status-text generation-note">
              Generation metrics were skipped in this retrieval-only run; those cards show n/a.
            </p>
          )}
        </div>
      )}

      {!loading && !error && !notFound && !results && (
        <p className="status-text">No evaluation metrics are available in the response.</p>
      )}
    </section>
  );
}
