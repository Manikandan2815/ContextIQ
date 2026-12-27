/**
 * ContextIQ API client.
 *
 * All requests use relative /api paths so the Vite dev proxy can forward them
 * to Flask and the UI works from a single link.
 */

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

export interface DocumentInfo {
  file_name: string;
  chunk_count: number;
  file_type?: string;
  pages?: number | null;
}

export interface DocumentsResponse {
  status: string;
  documents: DocumentInfo[];
}

export interface IngestResponse {
  status: string;
  file_name: string;
  pages: number;
  chunk_count: number;
}

export interface Citation {
  number: number;
  file_name: string;
  page: number;
  chunk_text: string;
}

export interface RetrievedChunk {
  number: number;
  rank: number;
  chunk_id: string;
  file_name: string;
  page: number | null;
  similarity_score: number | null;
  chunk_text: string;
}

export interface QueryResponse {
  status: string;
  question: string;
  answer: string;
  grounded: boolean;
  citations: Citation[];
  retrieved_chunks?: RetrievedChunk[];
  model?: string;
  top_k?: number;
  retrieval_ms?: number;
  generation_ms?: number;
}

export interface EvaluationConfig {
  top_k?: number;
  num_examples?: number;
  num_answerable?: number;
  num_unanswerable?: number;
  [key: string]: unknown;
}

export interface EvaluationResults {
  config?: EvaluationConfig;
  retrieval?: Record<string, number | null>;
  generation?: Record<string, number | string | null> | null;
  experiments?: unknown;
  [key: string]: unknown;
}

export interface EvaluationResponse {
  status: string;
  results?: EvaluationResults;
  message?: string;
}

export interface ExperimentSummary {
  chunk_size?: number;
  top_k?: number;
  rerank?: boolean | null;
  num_chunks?: number;
  hit_at_k?: number | null;
  recall_at_k?: number | null;
  mrr?: number | null;
  faithfulness?: number | null;
  answer_correctness?: number | null;
  negative_refusal_accuracy?: number | null;
  judge_mode?: string | null;
  [key: string]: unknown;
}

export interface ExperimentsResponse {
  status: string;
  rows?: ExperimentSummary[];
  message?: string;
}

/** Error that also keeps the HTTP status so pages can handle 404 specially. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

// In development, relative /api requests go through the Vite proxy to Flask.
// Set VITE_API_BASE_URL when the API is hosted on a different origin.
// On GitHub Pages the static frontend talks to the locally running Flask server.
const configuredApiBase = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');
const isGitHubPages =
  typeof window !== 'undefined' && /\.github\.io$/i.test(window.location.hostname);
const API_BASE_URL = configuredApiBase || (isGitHubPages ? 'http://127.0.0.1:5000' : '');
const BACKEND_DOWN_MESSAGE =
  'Backend not reachable on port 5000. Start the Flask server with "python run.py" and try again.';

/**
 * Fetch JSON from the backend and turn non-2xx responses into readable errors.
 */
async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch {
    throw new ApiError(0, BACKEND_DOWN_MESSAGE);
  }

  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const errorBody = data as { message?: string } | null;
    if (errorBody?.message) {
      throw new ApiError(response.status, errorBody.message);
    }
    if (response.status >= 500) {
      // The Vite proxy returns an empty 500 response when Flask is down.
      throw new ApiError(0, BACKEND_DOWN_MESSAGE);
    }
    throw new ApiError(response.status, `Request failed (${response.status}). Please try again.`);
  }

  return data as T;
}

/** Fetch the health status from the backend API. */
export async function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
}

/** List indexed documents with chunk counts plus optional page/type metadata. */
export async function getDocuments(): Promise<DocumentsResponse> {
  return requestJson<DocumentsResponse>('/api/documents?include_metadata=1', {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
}

/** Upload a PDF/TXT file; the backend saves it and rebuilds the index. */
export async function ingestDocument(file: File): Promise<IngestResponse> {
  const formData = new FormData();
  formData.append('file', file);

  // Do not set Content-Type manually: the browser adds the multipart boundary.
  return requestJson<IngestResponse>('/api/ingest', {
    method: 'POST',
    body: formData,
  });
}

/** Ask a question grounded in the indexed documents. */
export async function queryDocuments(
  question: string,
  topK = 4,
): Promise<QueryResponse> {
  return requestJson<QueryResponse>('/api/query', {
    method: 'POST',
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ question, top_k: topK }),
  });
}

/** Load the latest saved evaluation metrics. */
export async function getEvaluation(): Promise<EvaluationResponse> {
  return requestJson<EvaluationResponse>('/api/evaluation', {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
}

/** Load per-setting experiment results when the backend provides them. */
export async function getExperiments(): Promise<ExperimentsResponse> {
  return requestJson<ExperimentsResponse>('/api/experiments', {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
}
