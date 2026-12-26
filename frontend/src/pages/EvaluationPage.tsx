import { useCallback, useEffect, useState } from 'react';
import { getEvaluation, type EvaluationResponse } from '../api/client';

interface MetricRow {
  key: string;
  name: string;
  value: string;
}

/** Format a metric value for a plain table cell. */
function formatValue(value: unknown): string {
  if (value === null || value === undefined) {
    return 'n/a';
  }
  if (typeof value === 'number') {
    return Number.isInteger(value) ? String(value) : value.toFixed(4);
  }
  return String(value);
}

/** Turn a scalar metric object into table rows. */
function metricRows(block: Record<string, unknown> | null | undefined, prefix: string): MetricRow[] {
  if (!block) {
    return [];
  }
  return Object.entries(block)
    .filter(([, value]) => typeof value === 'number' || typeof value === 'string' || value === null)
    .map(([key, value]) => ({
      key: `${prefix}-${key}`,
      name: key.replaceAll('_', ' '),
      value: formatValue(value),
    }));
}

export function EvaluationPage() {
  const [response, setResponse] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadEvaluation = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getEvaluation();
      setResponse(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load evaluation results');
      setResponse(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadEvaluation();
  }, [loadEvaluation]);

  const results = response?.results;
  const config = results?.config ?? {};
  const summaryParts = [
    config.num_examples !== undefined ? `${String(config.num_examples)} examples` : null,
    config.num_answerable !== undefined ? `${String(config.num_answerable)} answerable` : null,
    config.num_unanswerable !== undefined ? `${String(config.num_unanswerable)} unanswerable` : null,
    config.top_k !== undefined ? `top_k ${String(config.top_k)}` : null,
  ].filter((part): part is string => part !== null);

  const rows = results
    ? [
        ...metricRows(results.retrieval, 'retrieval'),
        ...metricRows(results.generation, 'generation'),
      ]
    : [];

  return (
    <section className="page">
      <div className="page-heading">
        <h2>Evaluation</h2>
        <p>Latest saved retrieval and generation metrics from <code>GET /api/evaluation</code>.</p>
      </div>

      {loading && <p className="status-text">Loading evaluation metrics...</p>}
      {error && (
        <div className="card">
          <p className="notice error">{error}</p>
          <button className="btn-secondary" type="button" onClick={() => void loadEvaluation()}>
            Retry
          </button>
        </div>
      )}

      {!loading && !error && results && (
        <div className="card">
          <div className="card-header">
            <h3>Metrics</h3>
            <button className="btn-secondary" type="button" onClick={() => void loadEvaluation()}>
              Refresh
            </button>
          </div>

          {summaryParts.length > 0 && (
            <p className="status-text">{summaryParts.join(' · ')}</p>
          )}

          {rows.length === 0 ? (
            <p className="status-text">No metrics available in this evaluation result.</p>
          ) : (
            <table className="table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Value</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.key}>
                    <td className="metric-name">{row.name}</td>
                    <td className="mono">{row.value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {!results.generation && (
            <p className="status-text">Generation metrics were skipped (retrieval-only run).</p>
          )}
        </div>
      )}
    </section>
  );
}
