/**
 * ContextIQ API Client
 *
 * Centralized API client module for communicating with the Flask backend.
 * Provides strongly-typed helper functions for backend endpoints.
 */

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

// In development, VITE_API_BASE_URL defaults to http://localhost:5000.
// If empty, relative requests (e.g., '/api/health') use the Vite dev proxy.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:5000';

/**
 * Fetch the health status from the backend API.
 *
 * Sends an HTTP GET request to /api/health and returns the parsed JSON response.
 * Throws an Error if the HTTP status indicates failure or if network fails.
 */
export async function getHealth(): Promise<HealthResponse> {
  const url = `${API_BASE_URL}/api/health`;

  const response = await fetch(url, {
    method: 'GET',
    headers: {
      'Accept': 'application/json',
    },
  });

  if (!response.ok) {
    throw new Error(`Health check request failed: ${response.status} ${response.statusText}`);
  }

  const data: HealthResponse = await response.json();
  return data;
}
