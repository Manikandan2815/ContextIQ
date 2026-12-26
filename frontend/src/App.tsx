import { useState } from 'react';
import { ChatPage } from './pages/ChatPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { UploadPage } from './pages/UploadPage';
import './App.css';

type Page = 'upload' | 'chat' | 'evaluation';

const pages: { id: Page; label: string }[] = [
  { id: 'upload', label: 'Upload' },
  { id: 'chat', label: 'Chat' },
  { id: 'evaluation', label: 'Evaluation' },
];

export default function App() {
  const [page, setPage] = useState<Page>('upload');

  return (
    <div className="app-container">
      <header className="app-header">
        <div className="header-brand">
          <div className="brand-logo" aria-hidden="true">&#x2728;</div>
          <div>
            <h1 className="brand-title">ContextIQ</h1>
            <p className="brand-subtitle">Evaluated Retrieval-Augmented Generation</p>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Main navigation">
          {pages.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-tab ${page === item.id ? 'active' : ''}`}
              onClick={() => setPage(item.id)}
              aria-current={page === item.id ? 'page' : undefined}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="app-main">
        {page === 'upload' && <UploadPage />}
        {page === 'chat' && <ChatPage />}
        {page === 'evaluation' && <EvaluationPage />}
      </main>

      <footer className="app-footer">
        <p>ContextIQ — Evaluated RAG Engineering Portfolio</p>
      </footer>
    </div>
  );
}
