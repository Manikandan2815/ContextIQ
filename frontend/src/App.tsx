import React from 'react';
import { HealthStatus } from './components/HealthStatus';
import './App.css';

export const App: React.FC = () => {
  return (
    <div className="app-container">
      <header className="app-header">
        <div className="header-brand">
          <div className="brand-logo" aria-hidden="true">
            <span className="logo-sparkle">&#x2728;</span>
          </div>
          <div>
            <div className="brand-title-row">
              <h1 className="brand-title">ContextIQ</h1>
              <span className="milestone-badge">Milestone 8: Experiments &amp; Reranking</span>
            </div>
            <p className="brand-subtitle">
              Evaluated Retrieval-Augmented Generation (RAG) System
            </p>
          </div>
        </div>
        <div className="header-meta">
          <span className="meta-pill">React 19 + TypeScript</span>
          <span className="meta-pill">Flask REST API</span>
        </div>
      </header>

      <main className="app-main">
        <section className="architecture-overview" aria-label="Architecture Status">
          <div className="arch-card">
            <div className="arch-card-header">
              <span className="arch-step">01</span>
              <span className="arch-name">Frontend Client</span>
            </div>
            <p className="arch-desc">Vite + React single-page app with typed API client & reactive UI states.</p>
            <div className="arch-status active">Connected (Port 5173)</div>
          </div>

          <div className="arch-arrow" aria-hidden="true">&#x21C4;</div>

          <div className="arch-card">
            <div className="arch-card-header">
              <span className="arch-step">02</span>
              <span className="arch-name">Flask REST API</span>
            </div>
            <p className="arch-desc">Modular app factory with blueprint routing, CORS isolation, and health monitoring.</p>
            <div className="arch-status active">Listening (Port 5000)</div>
          </div>

          <div className="arch-arrow" aria-hidden="true">&#x2192;</div>

          <div className="arch-card active">
            <div className="arch-card-header">
              <span className="arch-step">03</span>
              <span className="arch-name">RAG Pipeline</span>
            </div>
            <p className="arch-desc">PyMuPDF ingestion and chunking, Sentence Transformers embeddings, FAISS index, optional cross-encoder reranking, Groq generation, and evaluation metrics.</p>
            <div className="arch-status active">Implemented (Milestones 2–8)</div>
          </div>
        </section>

        <section className="health-section" aria-label="System Health">
          <HealthStatus />
        </section>
      </main>

      <footer className="app-footer">
        <p>ContextIQ — Evaluated RAG Engineering Portfolio</p>
        <div className="footer-links">
          <span>Backend: <code>http://localhost:5000/api/health</code></span>
          <span>Frontend: <code>http://localhost:5173</code></span>
        </div>
      </footer>
    </div>
  );
};

export default App;
