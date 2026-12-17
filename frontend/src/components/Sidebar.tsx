import React from 'react';
import {
  LayoutDashboard,
  GitBranch,
  MessageSquare,
  FileCode2,
  GitFork,
  Activity,
  Gauge,
  ShieldAlert,
  Database,
  X,
} from 'lucide-react';
import { IngestionSummary } from '../types';

export type SidebarNavId =
  | 'dashboard'
  | 'analyzer'
  | 'chat'
  | 'explorer'
  | 'graph'
  | 'impact'
  | 'evaluation'
  | 'review';

interface SidebarProps {
  activeNav: SidebarNavId;
  onSelectNav: (nav: SidebarNavId) => void;
  activeRepo: IngestionSummary | null;
  backendHealthy: boolean | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeNav,
  onSelectNav,
  activeRepo,
  backendHealthy,
  mobileOpen,
  onCloseMobile,
}) => {
  const navItems: {
    id: SidebarNavId;
    label: string;
    icon: React.ReactNode;
    group: 'workspace' | 'intelligence';
  }[] = [
      { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={17} />, group: 'workspace' },
      { id: 'analyzer', label: 'Repository Analyzer', icon: <GitBranch size={17} />, group: 'workspace' },
      { id: 'chat', label: 'AI Chat', icon: <MessageSquare size={17} />, group: 'workspace' },
      { id: 'explorer', label: 'Source Explorer', icon: <FileCode2 size={17} />, group: 'workspace' },
      { id: 'graph', label: 'Dependency Graph', icon: <GitFork size={17} />, group: 'intelligence' },
      { id: 'impact', label: 'Change Impact', icon: <Activity size={17} />, group: 'intelligence' },
      { id: 'evaluation', label: 'RAG Evaluation', icon: <Gauge size={17} />, group: 'intelligence' },
      { id: 'review', label: 'AI Code Review', icon: <ShieldAlert size={17} />, group: 'intelligence' },
    ];

  const workspaceItems = navItems.filter((i) => i.group === 'workspace');
  const intelligenceItems = navItems.filter((i) => i.group === 'intelligence');

  const renderNavButton = (item: (typeof navItems)[number]) => {
    const isActive = activeNav === item.id;
    return (
      <button
        key={item.id}
        type="button"
        onClick={() => {
          onSelectNav(item.id);
          onCloseMobile();
        }}
        className={`nav-item ${isActive ? 'active' : ''}`}
      >
        <span
          style={{
            color: isActive
              ? item.group === 'intelligence'
                ? 'var(--accent-violet)'
                : 'var(--accent-cyan)'
              : 'inherit',
            display: 'inline-flex',
            alignItems: 'center',
          }}
        >
          {item.icon}
        </span>
        <span>{item.label}</span>
      </button>
    );
  };

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0, 0, 0, 0.58)',
            backdropFilter: 'blur(3px)',
            WebkitBackdropFilter: 'blur(3px)',
            zIndex: 45,
          }}
        />
      )}
      <aside className={`sidebar ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="sidebar-header">
          <div className="logo-badge">
            <Database size={19} />
          </div>
          <div className="logo-text">
            <h1>Codebase RAG</h1>
            <span>AI Platform</span>
          </div>
          {mobileOpen && (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
              style={{
                marginLeft: 'auto',
                background: 'transparent',
                border: 'none',
                color: 'var(--text-muted)',
                cursor: 'pointer',
                display: 'inline-flex',
                padding: '4px',
              }}
            >
              <X size={20} />
            </button>
          )}
        </div>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          <div
            style={{
              fontSize: '0.68rem',
              fontWeight: 700,
              color: 'var(--text-muted)',
              textTransform: 'uppercase',
              letterSpacing: '0.07em',
              padding: '2px 12px 4px',
            }}
          >
            Workspace
          </div>
          {workspaceItems.map(renderNavButton)}

          <div
            style={{
              fontSize: '0.68rem',
              fontWeight: 700,
              color: 'var(--text-muted)',
              textTransform: 'uppercase',
              letterSpacing: '0.07em',
              padding: '14px 12px 4px',
              marginTop: '4px',
              borderTop: '1px solid var(--border-subtle)',
            }}
          >
            Intelligence
          </div>
          {intelligenceItems.map(renderNavButton)}
        </nav>

        <div className="sidebar-footer" style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <div className="repo-pill">
            <div className="repo-pill-label">Active Workspace</div>
            <div className="repo-pill-value" title={activeRepo?.repo_url}>
              {activeRepo ? activeRepo.repo_url.replace('https://github.com/', '') : 'No Repository Selected'}
            </div>
            {activeRepo && (
              <div style={{ marginTop: '6px', display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap' }}>
                <span className="badge badge-success" style={{ fontSize: '0.65rem' }}>
                  <span className="status-dot"></span>
                  {activeRepo.indexed_chunks} chunks
                </span>
                <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                  {activeRepo.repo_id.substring(0, 8)}
                </span>
              </div>
            )}
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: '0.7rem',
              color: 'var(--text-muted)',
              padding: '0 2px',
            }}
          >
            <span>API Status</span>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '5px',
                fontWeight: 600,
                color:
                  backendHealthy === true
                    ? 'var(--accent-emerald)'
                    : backendHealthy === false
                      ? 'var(--accent-rose)'
                      : 'var(--text-secondary)',
              }}
            >
              <span
                className="status-dot"
                style={{
                  backgroundColor:
                    backendHealthy === true
                      ? 'var(--accent-emerald)'
                      : backendHealthy === false
                        ? 'var(--accent-rose)'
                        : 'var(--text-muted)',
                }}
              />
              {backendHealthy === true ? 'Online' : backendHealthy === false ? 'Offline' : 'Checking'}
            </span>
          </div>
        </div>
      </aside>
    </>
  );
};
