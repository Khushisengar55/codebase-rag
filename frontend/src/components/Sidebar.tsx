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
  User as UserIcon,
  LogOut,
} from 'lucide-react';
import { IngestionSummary, UserProfile } from '../types';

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
  user?: UserProfile | null;
  onLogout?: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeNav,
  onSelectNav,
  activeRepo,
  backendHealthy,
  mobileOpen,
  onCloseMobile,
  user,
  onLogout,
}) => {
  const navItems: {
    id: SidebarNavId;
    label: string;
    icon: React.ReactNode;
    group: 'workspace' | 'intelligence';
    accent: string;
  }[] = [
      { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={16} />, group: 'workspace', accent: 'var(--accent-cyan)' },
      { id: 'analyzer', label: 'Repository Analyzer', icon: <GitBranch size={16} />, group: 'workspace', accent: 'var(--accent-emerald)' },
      { id: 'chat', label: 'AI Chat', icon: <MessageSquare size={16} />, group: 'workspace', accent: 'var(--accent-blue)' },
      { id: 'explorer', label: 'Source Explorer', icon: <FileCode2 size={16} />, group: 'workspace', accent: 'var(--accent-violet)' },
      { id: 'graph', label: 'Dependency Graph', icon: <GitFork size={16} />, group: 'intelligence', accent: 'var(--accent-cyan)' },
      { id: 'impact', label: 'Change Impact', icon: <Activity size={16} />, group: 'intelligence', accent: 'var(--accent-amber)' },
      { id: 'evaluation', label: 'RAG Evaluation', icon: <Gauge size={16} />, group: 'intelligence', accent: 'var(--accent-indigo)' },
      { id: 'review', label: 'AI Code Review', icon: <ShieldAlert size={16} />, group: 'intelligence', accent: 'var(--accent-emerald)' },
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
          className={`nav-item-icon ${isActive ? 'active' : ''}`}
          style={{ color: item.accent }}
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
          className="sidebar-backdrop"
          onClick={onCloseMobile}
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
              className="sidebar-close-btn"
              aria-label="Close navigation menu"
              style={{
                marginLeft: 'auto',
                background: 'transparent',
                border: '1px solid var(--border-subtle)',
                borderRadius: '6px',
                color: 'var(--text-secondary)',
                cursor: 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                padding: '4px',
                flexShrink: 0,
              }}
            >
              <X size={18} />
            </button>
          )}
        </div>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          <div className="sidebar-section-label">
            Workspace
          </div>
          {workspaceItems.map(renderNavButton)}

          <div className="sidebar-section-label sidebar-section-divider">
            Intelligence
          </div>
          {intelligenceItems.map(renderNavButton)}
        </nav>

        <div className="sidebar-footer">
          <div className="repo-pill sidebar-workspace-pill">
            <div className="repo-pill-label">Active Workspace</div>
            <div className="repo-pill-value" title={activeRepo?.repo_url}>
              {activeRepo ? activeRepo.repo_url.replace('https://github.com/', '') : 'No Repository Selected'}
            </div>
            {activeRepo && (
              <div className="sidebar-workspace-meta" style={{ marginTop: '6px', display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap' }}>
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

          {user && (
            <div className="repo-pill sidebar-user-pill">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0, flex: 1 }}>
                <UserIcon size={14} color="var(--accent-cyan)" style={{ flexShrink: 0 }} />
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div
                    style={{
                      fontSize: '0.75rem',
                      fontWeight: 600,
                      color: 'var(--text-primary)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {user.full_name}
                  </div>
                  <div
                    style={{
                      fontSize: '0.66rem',
                      color: 'var(--text-muted)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {user.email}
                  </div>
                </div>
              </div>
              {onLogout && (
                <button
                  type="button"
                  onClick={() => {
                    onCloseMobile();
                    onLogout();
                  }}
                  className="header-action-btn header-signout-btn"
                  aria-label="Sign out"
                  title="Sign out"
                  style={{
                    borderRadius: '6px',
                    padding: '5px',
                    justifyContent: 'center',
                    flexShrink: 0,
                  }}
                >
                  <LogOut size={13} color="var(--accent-rose)" />
                </button>
              )}
            </div>
          )}

          <div className="sidebar-api-status">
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
