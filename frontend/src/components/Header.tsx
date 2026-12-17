import React from 'react';
import { Menu, Terminal, Sparkles, Moon, Sun } from 'lucide-react';
import { IngestionSummary } from '../types';
import { SidebarNavId } from './Sidebar';

export type ThemeMode = 'dark' | 'light';

interface HeaderProps {
  activeNav: SidebarNavId;
  activeRepo: IngestionSummary | null;
  theme: ThemeMode;
  onToggleTheme: () => void;
  backendHealthy: boolean | null;
  onToggleMobile: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  activeNav,
  activeRepo,
  theme,
  onToggleTheme,
  backendHealthy,
  onToggleMobile,
}) => {
  const getNavTitle = (nav: SidebarNavId) => {
    switch (nav) {
      case 'dashboard':
        return 'System Overview & Metrics';
      case 'analyzer':
        return 'Repository Ingestion & Indexing Engine';
      case 'chat':
        return 'Grounded Codebase Intelligence';
      case 'explorer':
        return 'Source Code & AST Chunk Viewer';
      case 'graph':
        return 'Static Dependency Graph';
      case 'impact':
        return 'Change Impact Analysis';
      case 'evaluation':
        return 'RAG Evaluation & Runtime Telemetry';
      case 'review':
        return 'AI Code Review Workbench';
    }
  };

  return (
    <header className="top-bar">
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px', minWidth: 0 }}>
        <button
          type="button"
          onClick={onToggleMobile}
          aria-label="Open navigation menu"
          style={{
            background: 'var(--bg-tertiary)',
            border: '1px solid var(--border-default)',
            borderRadius: '6px',
            color: 'var(--text-primary)',
            cursor: 'pointer',
            display: 'none',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '6px',
          }}
          className="mobile-menu-btn"
        >
          <Menu size={18} />
        </button>
        <div className="top-title">
          <Terminal size={17} color="var(--accent-cyan)" style={{ flexShrink: 0 }} />
          <h2>{getNavTitle(activeNav)}</h2>
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexShrink: 0 }}>
        {activeRepo ? (
          <span className="badge badge-success">
            <span className="status-dot"></span>
            <span className="header-stack-pill">Repo: </span>
            {activeRepo.repo_id.slice(0, 6)}
          </span>
        ) : (
          <span className="badge badge-info header-stack-pill">
            <span className="status-dot"></span>
            Ready for Analysis
          </span>
        )}

        <div
          className="header-stack-pill"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            background: 'var(--bg-tertiary)',
            padding: '5px 10px',
            borderRadius: '6px',
            border: '1px solid var(--border-default)',
            fontSize: '0.73rem',
            color: 'var(--text-secondary)',
          }}
          title={
            backendHealthy === true
              ? 'FastAPI backend connected (MiniLM + GroqCloud + ChromaDB)'
              : backendHealthy === false
              ? 'Backend unreachable'
              : 'Checking backend health'
          }
        >
          <Sparkles size={13} color="var(--accent-violet)" />
          <span>Groq + MiniLM + Chroma</span>
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          title={theme === 'dark' ? 'Switch to Light Mode (Premium Arctic)' : 'Switch to Dark Mode (Midnight Graphite)'}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '6px 10px',
            borderRadius: '8px',
            border: '1px solid var(--border-default)',
            background: 'var(--bg-tertiary)',
            color: 'var(--text-primary)',
            fontSize: '0.75rem',
            fontWeight: 600,
            cursor: 'pointer',
            transition: 'all 0.15s ease',
          }}
        >
          {theme === 'dark' ? (
            <>
              <Moon size={14} color="var(--accent-violet)" />
              <span>Dark</span>
            </>
          ) : (
            <>
              <Sun size={14} color="var(--accent-amber)" />
              <span>Light</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
};
