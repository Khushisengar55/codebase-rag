import React from 'react';
import { Menu, Terminal, Sparkles, Moon, Sun, LogOut } from 'lucide-react';
import { IngestionSummary, UserProfile } from '../types';
import { SidebarNavId } from './Sidebar';

export type ThemeMode = 'dark' | 'light';

interface HeaderProps {
  activeNav: SidebarNavId;
  activeRepo: IngestionSummary | null;
  theme: ThemeMode;
  onToggleTheme: () => void;
  backendHealthy: boolean | null;
  onToggleMobile: () => void;
  user?: UserProfile | null;
  onLogout?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  activeNav,
  activeRepo,
  theme,
  onToggleTheme,
  backendHealthy,
  onToggleMobile,
  user,
  onLogout,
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
            display: 'none',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '6px',
            borderRadius: '6px',
          }}
          className="header-action-btn mobile-menu-btn"
        >
          <Menu size={18} />
        </button>
        <div className="top-title">
          <span className="header-title-icon">
            <Terminal size={15} color="var(--accent-cyan)" />
          </span>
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
          className="header-stack-pill header-stack-chip"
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
          className="header-action-btn"
          aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          title={theme === 'dark' ? 'Switch to Light Mode (Premium Arctic)' : 'Switch to Dark Mode (Midnight Graphite)'}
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

        {user && onLogout && (
          <button
            type="button"
            onClick={onLogout}
            className="header-action-btn header-signout-btn"
            aria-label="Sign out"
            title={`Sign out (${user.email})`}
          >
            <LogOut size={14} color="var(--accent-rose)" />
            <span className="header-stack-pill">Sign Out</span>
          </button>
        )}
      </div>
    </header>
  );
};
