/**
 * ContextIQ API Client
 *
 * Centralized API client module for communicating with the Flask backend.
 * Provides typed helpers for every endpoint used by the UI.
 */

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

export interface DocumentInfo {
  file_name: string;
  chunk_count: number;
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

export interface QueryResponse {
  status: string;
  question: string;
  answer: string;
  grounded: boolean;
  citations: Citation[];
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
  [key: string]: unknown;
}

export interface EvaluationResponse {
  status: string;
  results?: EvaluationResults;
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
// Set VITE_API_BASE_URL only when the API is hosted on a different origin.
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

/**
 * Fetch JSON from the backend and turn non-2xx responses into readable errors.
 */
async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch {
    throw new ApiError(
      0,
      'We could not reach the backend. Make sure the server is running, then try again.',
    );
  }

  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const errorBody = data as { message?: string } | null;
    throw new ApiError(
      response.status,
      errorBody?.message ?? `Request failed (${response.status}). Please try again.`,
    );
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

/** List uploaded documents and their chunk counts. */
export async function getDocuments(): Promise<DocumentsResponse> {
  return requestJson<DocumentsResponse>('/api/documents', {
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
