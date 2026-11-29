import React from 'react';
import { Menu, Terminal, Sparkles } from 'lucide-react';
import { NavTab, IngestionSummary } from '../types';

interface HeaderProps {
  activeTab: NavTab;
  activeRepo: IngestionSummary | null;
  onToggleMobile: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  activeRepo,
  onToggleMobile,
}) => {
  const getTabTitle = (tab: NavTab) => {
    switch (tab) {
      case 'dashboard':
        return 'System Overview & Metrics';
      case 'analyzer':
        return 'Repository Ingestion & Indexing Engine';
      case 'chat':
        return 'Grounded Codebase Intelligence';
      case 'explorer':
        return 'Source Code & AST Chunk Viewer';
    }
  };

  return (
    <header className="top-bar">
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <button
          onClick={onToggleMobile}
          style={{
            background: 'transparent',
            border: 'none',
            color: 'var(--text-secondary)',
            cursor: 'pointer',
            display: 'none',
          }}
          className="mobile-menu-btn"
        >
          <Menu size={20} />
        </button>
        <div className="top-title">
          <Terminal size={18} color="var(--accent-cyan)" />
          <h2>{getTabTitle(activeTab)}</h2>
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
        {activeRepo ? (
          <span className="badge badge-success">
            <span className="status-dot"></span>
            Repo Isolated: {activeRepo.repo_id.slice(0, 6)}
          </span>
        ) : (
          <span className="badge badge-info">
            <span className="status-dot"></span>
            Ready for Analysis
          </span>
        )}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            background: 'var(--bg-tertiary)',
            padding: '6px 12px',
            borderRadius: '6px',
            border: '1px solid var(--border-subtle)',
            fontSize: '0.75rem',
            color: 'var(--text-secondary)',
          }}
        >
          <Sparkles size={14} color="var(--accent-cyan)" />
          <span>GroqCloud + MiniLM + ChromaDB</span>
        </div>
      </div>
    </header>
  );
};
