import { useEffect, useState } from 'react';
import {
  ApiError,
  getEvaluation,
  getExperiments,
  type EvaluationResponse,
  type EvaluationResults,
  type ExperimentSummary,
  type ExperimentsResponse,
} from '../api/client';
import { RefreshIcon } from '../components/Icons';
import { formatMetric } from '../utils/files';

type MetricBlock = 'retrieval' | 'generation';

interface MetricDefinition {
  key: string;
  label: string;
  block: MetricBlock;
}

interface EvaluationBundle {
  response: EvaluationResponse | null;
  notFound: boolean;
  error: string | null;
  experiments: ExperimentSummary[];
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

/** Accept direct summaries or entries that wrap a summary plus setting keys. */
function normalizeExperimentRows(raw: unknown): ExperimentSummary[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const rows: ExperimentSummary[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') {
      continue;
    }
    const record = entry as Record<string, unknown>;
    const summary = record.summary;
    if (summary && typeof summary === 'object') {
      const row: ExperimentSummary = { ...(summary as ExperimentSummary) };
      for (const key of ['chunk_size', 'top_k', 'rerank'] as const) {
        if (row[key] === undefined && record[key] !== undefined) {
          (row as Record<string, unknown>)[key] = record[key];
        }
      }
      rows.push(row);
    } else {
      rows.push(record as ExperimentSummary);
    }
  }
  return rows;
}

async function fetchEvaluationBundle(): Promise<EvaluationBundle> {
  let evaluation: EvaluationResponse;
  try {
    evaluation = await getEvaluation();
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return { response: null, notFound: true, error: null, experiments: [] };
    }
    return {
      response: null,
      notFound: false,
      error: err instanceof Error ? err.message : 'Could not load evaluation results.',
      experiments: [],
    };
  }

  let experiments = normalizeExperimentRows(evaluation.results?.experiments);
  if (experiments.length === 0) {
    try {
      const experimentResponse: ExperimentsResponse = await getExperiments();
      experiments = normalizeExperimentRows(experimentResponse.rows);
    } catch {
      // Experiment results are optional; the metric tiles still stand alone.
      experiments = [];
    }
  }

  return { response: evaluation, notFound: false, error: null, experiments };
}

export function EvaluationPage() {
  const [response, setResponse] = useState<EvaluationResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void fetchEvaluationBundle().then((bundle) => {
      if (!active) {
        return;
      }
      setResponse(bundle.response);
      setExperiments(bundle.experiments);
      setNotFound(bundle.notFound);
      setError(bundle.error);
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, []);

  const refresh = async () => {
    setLoading(true);
    setError(null);
    setNotFound(false);
    const bundle = await fetchEvaluationBundle();
    setResponse(bundle.response);
    setExperiments(bundle.experiments);
    setNotFound(bundle.notFound);
    setError(bundle.error);
    setLoading(false);
  };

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

  const hasRerank = experiments.some((row) => typeof row.rerank === 'boolean');
  const hasChunks = experiments.some((row) => typeof row.num_chunks === 'number');

  return (
    <section className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Evaluation</h1>
          <p className="page-subtitle">
            Latest saved retrieval and generation metrics from <code>GET /api/evaluation</code>.
          </p>
        </div>
        {!loading && !notFound && !error && results && (
          <div className="page-actions">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void refresh()}
              disabled={loading}
            >
              <RefreshIcon size={13} />
              <span>Refresh</span>
            </button>
          </div>
        )}
      </div>

      {loading && (
        <p className="panel-message" role="status">
          Loading evaluation metrics...
        </p>
      )}

      {!loading && error && (
        <div className="panel empty-panel" role="alert">
          <h2 className="panel-heading">Evaluation unavailable</h2>
          <p>{error}</p>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void refresh()}
          >
            Retry
          </button>
        </div>
      )}

      {!loading && notFound && (
        <div className="panel empty-panel">
          <h2 className="panel-heading">No evaluation results yet</h2>
          <p>
            No saved metrics were found. Run <code>python run_evaluation.py</code> from the
            backend folder to generate them:
          </p>
          <pre className="code-block mono">
            <code>{'cd backend\npython run_evaluation.py'}</code>
          </pre>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void refresh()}
          >
            Check again
          </button>
        </div>
      )}

      {!loading && !error && !notFound && results && (
        <>
          <div className="section-head">
            <h2 className="section-heading">Saved metrics</h2>
            {summaryParts.length > 0 && (
              <span className="section-meta mono">{summaryParts.join(' · ')}</span>
            )}
          </div>

          <ul className="metric-tiles">
            {metricCards.map((metric) => {
              const barWidth =
                metric.value === null
                  ? 0
                  : Math.min(100, Math.max(0, metric.value * 100));

              return (
                <li
                  className={`metric-tile${metric.value === null ? ' is-missing' : ''}`}
                  key={metric.key}
                >
                  <span className="metric-label">{metric.label}</span>
                  <span className="metric-value mono">{formatMetric(metric.value)}</span>
                  <span className="metric-track" aria-hidden="true">
                    {metric.value !== null && (
                      <span className="metric-fill" style={{ width: `${barWidth}%` }} />
                    )}
                  </span>
                </li>
              );
            })}
          </ul>

          {results.generation == null && (
            <p className="section-note">
              Generation metrics were skipped in this run; those values show n/a.
            </p>
          )}

          {experiments.length > 0 && (
            <div className="table-panel experiments-panel">
              <div className="section-head section-head-padded">
                <h2 className="section-heading">Per-setting results</h2>
                <span className="section-meta mono">{experiments.length} settings</span>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Chunk size</th>
                      <th scope="col">top_k</th>
                      {hasRerank && <th scope="col">Rerank</th>}
                      {hasChunks && <th scope="col">Chunks</th>}
                      <th scope="col">Hit@k</th>
                      <th scope="col">Recall@k</th>
                      <th scope="col">MRR</th>
                      <th scope="col">Faithfulness</th>
                      <th scope="col">Answer correctness</th>
                      <th scope="col">Refusal accuracy</th>
                    </tr>
                  </thead>
                  <tbody>
                    {experiments.map((row, index) => (
                      <tr key={`${row.chunk_size ?? 'x'}-${row.top_k ?? 'x'}-${row.rerank ?? 'x'}-${index}`}>
                        <td className="mono">{row.chunk_size ?? 'n/a'}</td>
                        <td className="mono">{row.top_k ?? 'n/a'}</td>
                        {hasRerank && (
                          <td className="mono">
                            {row.rerank === true ? 'yes' : row.rerank === false ? 'no' : 'n/a'}
                          </td>
                        )}
                        {hasChunks && <td className="mono">{row.num_chunks ?? 'n/a'}</td>}
                        <td className="mono">{formatMetric(row.hit_at_k)}</td>
                        <td className="mono">{formatMetric(row.recall_at_k)}</td>
                        <td className="mono">{formatMetric(row.mrr)}</td>
                        <td className="mono">{formatMetric(row.faithfulness)}</td>
                        <td className="mono">{formatMetric(row.answer_correctness)}</td>
                        <td className="mono">{formatMetric(row.negative_refusal_accuracy)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {!loading && !error && !notFound && !results && (
        <p className="panel-message">No evaluation metrics are available in the response.</p>
      )}
    </section>
  );
}
