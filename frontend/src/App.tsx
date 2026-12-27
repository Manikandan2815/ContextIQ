import { useEffect, useState } from 'react';
import { getHealth } from './api/client';
import { MoonIcon, SunIcon } from './components/Icons';
import { ChatPage } from './pages/ChatPage';
import { DocumentsPage } from './pages/DocumentsPage';
import { EvaluationPage } from './pages/EvaluationPage';
import './App.css';

type Page = 'chat' | 'documents' | 'evaluation';
type Theme = 'dark' | 'light';
type BackendState = 'checking' | 'online' | 'offline';

const PAGES: { id: Page; label: string }[] = [
  { id: 'chat', label: 'Chat' },
  { id: 'documents', label: 'Documents' },
  { id: 'evaluation', label: 'Evaluation' },
];

/** Follow prefers-color-scheme on first load; the toggle only lives in memory. */
function getInitialTheme(): Theme {
  const preset = document.documentElement.dataset.theme;
  if (preset === 'light' || preset === 'dark') {
    return preset;
  }
  return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}

export default function App() {
  const [page, setPage] = useState<Page>('chat');
  const [theme, setTheme] = useState<Theme>(getInitialTheme);
  const [backendState, setBackendState] = useState<BackendState>('checking');
  const [backendDetail, setBackendDetail] = useState('');

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
  }, [theme]);

  // Poll /api/health so the status dot in the top bar stays current.
  useEffect(() => {
    let active = true;
    const checkHealth = () => {
      getHealth()
        .then((health) => {
          if (active) {
            setBackendState(health.status === 'ok' ? 'online' : 'offline');
            setBackendDetail(health.service);
          }
        })
        .catch((err: unknown) => {
          if (active) {
            setBackendState('offline');
            setBackendDetail(err instanceof Error ? err.message : 'Backend not reachable');
          }
        });
    };
    checkHealth();
    const timer = window.setInterval(checkHealth, 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  const statusLabel =
    backendState === 'online'
      ? 'API online'
      : backendState === 'offline'
        ? 'API offline'
        : 'API checking';
  const nextTheme = theme === 'dark' ? 'light' : 'dark';

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>

      <header className="topbar">
        <div className="topbar-left">
          <span className="wordmark">ContextIQ</span>
          <nav className="topbar-nav" aria-label="Primary navigation">
            {PAGES.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-tab${page === item.id ? ' is-active' : ''}`}
                onClick={() => setPage(item.id)}
                aria-current={page === item.id ? 'page' : undefined}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>

        <div className="topbar-right">
          <span
            className="api-status"
            title={backendDetail || statusLabel}
            aria-label={`Backend status: ${statusLabel}`}
          >
            <span className={`status-dot is-${backendState}`} aria-hidden="true" />
            <span className="status-label">{statusLabel}</span>
          </span>
          <button
            type="button"
            className="theme-toggle"
            onClick={() => setTheme(nextTheme)}
            aria-label={`Switch to ${nextTheme} theme`}
            title={`Switch to ${nextTheme} theme`}
          >
            {theme === 'dark' ? <SunIcon size={15} /> : <MoonIcon size={15} />}
          </button>
        </div>
      </header>

      <main id="main-content" className="app-main">
        {/* Chat stays mounted so in-memory conversation survives tab switches. */}
        <div hidden={page !== 'chat'}>
          <ChatPage />
        </div>
        {page === 'documents' && <DocumentsPage />}
        {page === 'evaluation' && <EvaluationPage />}
      </main>
    </>
  );
}
