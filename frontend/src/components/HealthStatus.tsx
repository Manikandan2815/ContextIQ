import React, { useState, useEffect, useCallback } from 'react';
import { getHealth, type HealthResponse } from '../api/client';
import './HealthStatus.css';

export const HealthStatus: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);

  const fetchHealth = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getHealth();
      setHealth(data);
      setLastChecked(new Date());
    } catch (err: unknown) {
      if (err instanceof Error) {
        setError(err.message);
      } else {
        setError('Unknown error connecting to backend');
      }
      setHealth(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchHealth();
  }, [fetchHealth]);

  return (
    <div className="health-card" id="health-status-card">
      <div className="health-header">
        <div className="health-title-group">
          <div className="icon-pulse-container">
            <span
              className={`status-dot ${loading ? 'loading' : health ? 'online' : 'offline'}`}
              id="health-status-dot"
            />
          </div>
          <div>
            <h2 className="health-title">Backend Connectivity</h2>
            <p className="health-subtitle">Endpoint: <code>GET /api/health</code></p>
          </div>
        </div>

        <button
          id="health-refresh-btn"
          className="refresh-btn"
          onClick={fetchHealth}
          disabled={loading}
          aria-label="Refresh health status"
        >
          {loading ? (
            <span className="spinner" aria-hidden="true" />
          ) : (
            <span className="refresh-icon" aria-hidden="true">&#x21bb;</span>
          )}
          {loading ? 'Testing...' : 'Test Connection'}
        </button>
      </div>

      <div className="health-body">
        {loading && !health && (
          <div className="state-container loading-state" id="health-loading-state">
            <div className="loading-animation">
              <span className="pulsing-ring" />
            </div>
            <p className="state-message">Pinging Flask API at <code>http://localhost:5000</code>...</p>
          </div>
        )}

        {error && (
          <div className="state-container error-state" id="health-error-state">
            <div className="state-badge error-badge">
              <span className="badge-icon">&#x26A0;</span> Connection Failed
            </div>
            <p className="error-message">{error}</p>
            <div className="troubleshooting-box">
              <p className="troubleshoot-title">Troubleshooting:</p>
              <ul>
                <li>Verify the backend is running: <code>cd backend && python run.py</code></li>
                <li>Confirm Flask is listening on port <code>5000</code></li>
                <li>Check that CORS permits <code>http://localhost:5173</code></li>
              </ul>
            </div>
          </div>
        )}

        {health && !error && (
          <div className="state-container success-state" id="health-success-state">
            <div className="status-banner">
              <div className="state-badge success-badge" id="health-status-badge">
                <span className="badge-icon">&#x2713;</span> Operational
              </div>
              {lastChecked && (
                <span className="timestamp">
                  Checked: {lastChecked.toLocaleTimeString()}
                </span>
              )}
            </div>

            <div className="metrics-grid">
              <div className="metric-item">
                <span className="metric-label">Service</span>
                <span className="metric-value">{health.service}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Status</span>
                <span className="metric-value highlight-success">{health.status.toUpperCase()}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">API Version</span>
                <span className="metric-value">{health.version}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Protocol</span>
                <span className="metric-value">REST / JSON</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
