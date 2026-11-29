import React from 'react';
import {
  LayoutDashboard,
  GitBranch,
  MessageSquare,
  FileCode2,
  Database,
  X,
} from 'lucide-react';
import { NavTab, IngestionSummary } from '../types';

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  activeRepo: IngestionSummary | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  activeRepo,
  mobileOpen,
  onCloseMobile,
}) => {
  const navItems: { id: NavTab; label: string; icon: React.ReactNode }[] = [
    { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={18} /> },
    { id: 'analyzer', label: 'Repository Analyzer', icon: <GitBranch size={18} /> },
    { id: 'chat', label: 'AI Codebase Chat', icon: <MessageSquare size={18} /> },
    { id: 'explorer', label: 'Source Explorer', icon: <FileCode2 size={18} /> },
  ];

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.6)',
            zIndex: 45,
          }}
        />
      )}
      <aside className={`sidebar ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="sidebar-header">
          <div className="logo-badge">
            <Database size={20} />
          </div>
          <div className="logo-text">
            <h1>Codebase RAG</h1>
            <span>AI Assistant</span>
          </div>
          {mobileOpen && (
            <button
              onClick={onCloseMobile}
              style={{
                marginLeft: 'auto',
                background: 'transparent',
                border: 'none',
                color: 'var(--text-muted)',
                cursor: 'pointer',
              }}
            >
              <X size={20} />
            </button>
          )}
        </div>

        <nav className="sidebar-nav">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => {
                onSelectTab(item.id);
                onCloseMobile();
              }}
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="repo-pill">
            <div className="repo-pill-label">Active Workspace</div>
            <div className="repo-pill-value">
              {activeRepo ? activeRepo.repo_url.replace('https://github.com/', '') : 'No Repository Selected'}
            </div>
            {activeRepo && (
              <div style={{ marginTop: '6px', display: 'flex', gap: '6px', alignItems: 'center' }}>
                <span className="badge badge-success" style={{ fontSize: '0.65rem' }}>
                  <span className="status-dot"></span>
                  {activeRepo.indexed_chunks} chunks
                </span>
                <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>
                  ID: {activeRepo.repo_id.substring(0, 8)}...
                </span>
              </div>
            )}
          </div>
        </div>
      </aside>
    </>
  );
};
