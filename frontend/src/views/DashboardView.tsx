import React from 'react';
import {
  FileCode,
  Layers,
  Sparkles,
  GitPullRequest,
  CheckCircle2,
  ArrowRight,
  ShieldCheck,
  Cpu,
} from 'lucide-react';
import { IngestionSummary, NavTab } from '../types';

interface DashboardViewProps {
  activeRepo: IngestionSummary | null;
  onNavigate: (tab: NavTab) => void;
}

export const DashboardView: React.FC<DashboardViewProps> = ({
  activeRepo,
  onNavigate,
}) => {
  const isIndexReady = activeRepo && activeRepo.indexing_status === 'completed';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Welcome Banner */}
      <div
        className="card"
        style={{
          background: 'linear-gradient(135deg, rgba(6, 182, 212, 0.08), rgba(59, 130, 246, 0.04))',
          borderColor: 'rgba(6, 182, 212, 0.2)',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '20px',
        }}
      >
        <div>
          <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--text-primary)' }}>
            Codebase RAG Assistant Architecture
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', marginTop: '6px', maxWidth: '640px' }}>
            Production-grade developer intelligence powered by AST-level parsing, local Sentence Transformers (all-MiniLM-L6-v2) embeddings,
            GroqCloud (openai/gpt-oss-20b) generation, ChromaDB (codebase_rag_local) vector index, and strictly grounded citations.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '12px' }}>
          <button onClick={() => onNavigate('analyzer')} className="btn btn-primary">
            <GitPullRequest size={16} />
            Ingest Repository
          </button>
          <button
            onClick={() => onNavigate('chat')}
            className="btn btn-secondary"
            disabled={!isIndexReady}
          >
            <Sparkles size={16} />
            Start AI Chat
          </button>
        </div>
      </div>

      {/* Metrics Grid */}
      <div className="metrics-grid">
        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Processed Files</span>
            <FileCode size={16} color="var(--accent-cyan)" />
          </div>
          <div className="metric-value">
            {activeRepo ? activeRepo.files_processed : 0}
          </div>
          <div className="metric-meta">
            {activeRepo ? `${activeRepo.total_files_discovered} total scanned` : 'No active repository'}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Indexed AST Chunks</span>
            <Layers size={16} color="var(--accent-blue)" />
          </div>
          <div className="metric-value">
            {activeRepo ? activeRepo.indexed_chunks : 0}
          </div>
          <div className="metric-meta">
            {activeRepo ? `${activeRepo.total_chunks} parsed chunks` : '3072-dim embeddings'}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Active Languages</span>
            <Cpu size={16} color="var(--accent-indigo)" />
          </div>
          <div className="metric-value">
            {activeRepo ? Object.keys(activeRepo.language_counts).length : 0}
          </div>
          <div className="metric-meta">
            {activeRepo && Object.keys(activeRepo.language_counts).length > 0
              ? Object.keys(activeRepo.language_counts).slice(0, 3).join(', ')
              : 'Python, TS, JS, Go, Rust'}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Security & Isolation</span>
            <ShieldCheck size={16} color="var(--accent-emerald)" />
          </div>
          <div className="metric-value" style={{ fontSize: '1.25rem', marginTop: '6px' }}>
            Strict Repo Filter
          </div>
          <div className="metric-meta">Zero cross-tenant leakage</div>
        </div>
      </div>

      {/* Active Repository Overview */}
      {activeRepo ? (
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <CheckCircle2 size={18} color="var(--accent-emerald)" />
                Current Repository Status
              </div>
              <div className="card-desc">Detailed metadata and index status</div>
            </div>
            <span
              className={`badge ${
                activeRepo.indexing_status === 'completed'
                  ? 'badge-success'
                  : activeRepo.indexing_status === 'failed'
                  ? 'badge-danger'
                  : 'badge-warning'
              }`}
            >
              <span className="status-dot"></span>
              {activeRepo.indexing_status.toUpperCase()}
            </span>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
              gap: '16px',
            }}
          >
            <div
              style={{
                background: 'var(--bg-tertiary)',
                padding: '16px',
                borderRadius: '8px',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>REPOSITORY URL</div>
              <div
                style={{
                  fontSize: '0.875rem',
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--accent-cyan)',
                  marginTop: '4px',
                  wordBreak: 'break-all',
                }}
              >
                {activeRepo.repo_url}
              </div>
            </div>

            <div
              style={{
                background: 'var(--bg-tertiary)',
                padding: '16px',
                borderRadius: '8px',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>ISOLATION IDENTIFIER</div>
              <div
                style={{
                  fontSize: '0.875rem',
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--text-primary)',
                  marginTop: '4px',
                }}
              >
                {activeRepo.repo_id}
              </div>
            </div>
          </div>

          <div style={{ marginTop: '20px' }}>
            <div style={{ fontSize: '0.8125rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '8px' }}>
              Detected Languages & File Counts
            </div>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {Object.entries(activeRepo.language_counts).map(([lang, count]) => (
                <span
                  key={lang}
                  style={{
                    background: 'var(--bg-input)',
                    border: '1px solid var(--border-subtle)',
                    padding: '6px 12px',
                    borderRadius: '6px',
                    fontSize: '0.75rem',
                    color: 'var(--text-primary)',
                  }}
                >
                  <strong style={{ color: 'var(--accent-cyan)' }}>{lang}</strong>: {count} {count === 1 ? 'file' : 'files'}
                </span>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div
          className="card"
          style={{
            textAlign: 'center',
            padding: '48px 24px',
            borderStyle: 'dashed',
          }}
        >
          <GitPullRequest size={36} color="var(--text-muted)" style={{ margin: '0 auto 12px' }} />
          <h3 style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)' }}>
            No Repository Loaded
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8125rem', marginTop: '6px', maxWidth: '420px', margin: '6px auto 16px' }}>
            Clone and index a GitHub repository using the Repository Analyzer to unlock semantic Q&A and code exploration.
          </p>
          <button onClick={() => onNavigate('analyzer')} className="btn btn-primary">
            Open Repository Analyzer
            <ArrowRight size={16} />
          </button>
        </div>
      )}
    </div>
  );
};
