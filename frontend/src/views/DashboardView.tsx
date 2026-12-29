import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  FileCode,
  Layers,
  Sparkles,
  GitPullRequest,
  CheckCircle2,
  ArrowRight,
  ShieldCheck,
  Loader2,
  AlertCircle,
  RefreshCw,
  BarChart3,
  BookOpen,
  Braces,
  Gauge,
  Play,
  FileText,
  Scale,
  FolderGit2,
  Trash2,
  FolderOpen,
} from 'lucide-react';
import {
  IngestionSummary,
  NavTab,
  ProjectOverviewResponse,
  RepoAnalyticsResponse,
  EvalTelemetryMetricsResponse,
  EvalRunResponse,
  EvalDatasetItem,
  SavedProject,
  SearchMode,
} from '../types';
import { apiClient, ApiError } from '../api/client';
import { formatSavedProjectLabel, formatShortTimestamp } from '../utils/workspace';

interface DashboardViewProps {
  activeRepo: IngestionSummary | null;
  onNavigate: (tab: NavTab) => void;
  focusSection?: 'overview' | 'evaluation';
  savedProjects?: SavedProject[];
  isLoadingProjects?: boolean;
  projectsError?: string | null;
  deletingRepoId?: string | null;
  onSelectProject?: (project: SavedProject) => void;
  onDeleteProject?: (repoId: string) => Promise<void>;
  onRefreshProjects?: () => void;
}

const CHART_PALETTE = [
  'var(--chart-cyan)',
  'var(--chart-violet)',
  'var(--chart-blue)',
  'var(--chart-emerald)',
  'var(--chart-amber)',
  'var(--chart-indigo)',
];

const LANGUAGE_COLOR_MAP: Record<string, string> = {
  python: 'var(--chart-cyan)',
  'jupyter notebook': 'var(--chart-amber)',
  typescript: 'var(--chart-violet)',
  javascript: 'var(--chart-blue)',
  markdown: 'var(--chart-emerald)',
  json: 'var(--chart-indigo)',
  yaml: 'var(--chart-violet)',
};

function getLanguageColor(language: string, index: number): string {
  const mapped = LANGUAGE_COLOR_MAP[language.trim().toLowerCase()];
  return mapped || CHART_PALETTE[index % CHART_PALETTE.length];
}

export const DashboardView: React.FC<DashboardViewProps> = ({
  activeRepo,
  onNavigate,
  focusSection = 'overview',
  savedProjects = [],
  isLoadingProjects = false,
  projectsError = null,
  deletingRepoId = null,
  onSelectProject,
  onDeleteProject,
  onRefreshProjects,
}) => {
  const isIndexReady = activeRepo && activeRepo.indexing_status === 'completed';
  const [confirmDeleteRepoId, setConfirmDeleteRepoId] = useState<string | null>(null);
  const [projectDeleteError, setProjectDeleteError] = useState<string | null>(null);
  const [analytics, setAnalytics] = useState<RepoAnalyticsResponse | null>(null);
  const [isLoadingAnalytics, setIsLoadingAnalytics] = useState(false);
  const [analyticsError, setAnalyticsError] = useState<string | null>(null);
  const [overview, setOverview] = useState<ProjectOverviewResponse | null>(null);
  const [isLoadingOverview, setIsLoadingOverview] = useState(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  // Saved RAG Telemetry state (GET /api/eval/metrics)
  const [evalMetrics, setEvalMetrics] = useState<EvalTelemetryMetricsResponse | null>(null);
  const [isLoadingEvalMetrics, setIsLoadingEvalMetrics] = useState(false);
  const [evalMetricsError, setEvalMetricsError] = useState<string | null>(null);

  // Fresh Retrieval Evaluation state (POST /api/eval/run)
  const [evalQueryInput, setEvalQueryInput] = useState('');
  const [evalFilesInput, setEvalFilesInput] = useState('');
  const [evalSymbolsInput, setEvalSymbolsInput] = useState('');
  const [evalSearchMode, setEvalSearchMode] = useState<SearchMode>('hybrid');
  const [evalTopK, setEvalTopK] = useState<number>(5);
  const [evalValidationError, setEvalValidationError] = useState<string | null>(null);
  const [evalRunResult, setEvalRunResult] = useState<EvalRunResponse | null>(null);
  const [isRunningEval, setIsRunningEval] = useState(false);
  const [evalRunError, setEvalRunError] = useState<string | null>(null);

  const isMountedRef = useRef(true);
  const activeRepoIdRef = useRef<string | null>(null);
  const evalRunInFlightRef = useRef(false);
  const evalSectionRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (focusSection === 'evaluation') {
      const raf = window.requestAnimationFrame(() => {
        evalSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      return () => window.cancelAnimationFrame(raf);
    }
  }, [focusSection]);

  const fetchEvalMetrics = useCallback(async (repoId?: string, isCancelled?: () => boolean) => {
    setIsLoadingEvalMetrics(true);
    setEvalMetricsError(null);
    try {
      const data = await apiClient.getEvalMetrics(repoId);
      if (isCancelled?.() || !isMountedRef.current) return;
      if (repoId && activeRepoIdRef.current !== repoId) return;
      setEvalMetrics(data);
    } catch (err: any) {
      if (isCancelled?.() || !isMountedRef.current) return;
      if (repoId && activeRepoIdRef.current !== repoId) return;
      setEvalMetrics(null);
      setEvalMetricsError(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to load saved evaluation telemetry.'
      );
    } finally {
      if (!isCancelled?.() && isMountedRef.current) {
        setIsLoadingEvalMetrics(false);
      }
    }
  }, []);

  useEffect(() => {
    const repoId = activeRepo?.repo_id ?? null;
    activeRepoIdRef.current = repoId;

    setEvalMetrics(null);
    setEvalRunResult(null);
    setEvalRunError(null);
    setEvalValidationError(null);
    setIsRunningEval(false);
    evalRunInFlightRef.current = false;

    let cancelled = false;
    void fetchEvalMetrics(repoId ?? undefined, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [activeRepo?.repo_id, fetchEvalMetrics]);

  const handleRunEvaluation = async () => {
    if (!activeRepo || activeRepo.indexing_status !== 'completed') return;
    const cleanQuery = evalQueryInput.trim();
    if (!cleanQuery) {
      setEvalValidationError('Please enter a query to evaluate retrieval.');
      return;
    }
    if (evalRunInFlightRef.current || isRunningEval) return;

    setEvalValidationError(null);
    const targetRepoId = activeRepo.repo_id;
    const relevantFiles = evalFilesInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const expectedSymbols = evalSymbolsInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    const dataset: EvalDatasetItem[] = [
      {
        query: cleanQuery,
        ...(relevantFiles.length > 0 ? { relevant_files: relevantFiles } : {}),
        ...(expectedSymbols.length > 0 ? { expected_symbols: expectedSymbols } : {}),
      },
    ];

    evalRunInFlightRef.current = true;
    setIsRunningEval(true);
    setEvalRunError(null);

    try {
      const data = await apiClient.runRetrievalEvaluation({
        repo_id: targetRepoId,
        dataset,
        top_k: evalTopK,
        search_mode: evalSearchMode,
      });
      if (!isMountedRef.current || activeRepoIdRef.current !== targetRepoId) return;
      setEvalRunResult(data);
      void fetchEvalMetrics(targetRepoId);
    } catch (err: any) {
      if (!isMountedRef.current || activeRepoIdRef.current !== targetRepoId) return;
      setEvalRunResult(null);
      setEvalRunError(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to execute retrieval evaluation.'
      );
    } finally {
      evalRunInFlightRef.current = false;
      if (isMountedRef.current && activeRepoIdRef.current === targetRepoId) {
        setIsRunningEval(false);
      }
    }
  };

  const fetchAnalytics = useCallback(async (repoId: string, isCancelled?: () => boolean) => {
    setIsLoadingAnalytics(true);
    setAnalyticsError(null);
    try {
      const data = await apiClient.getRepoAnalytics(repoId);
      if (isCancelled?.()) return;
      setAnalytics(data);
    } catch (err: any) {
      if (isCancelled?.()) return;
      const msg =
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to load repository analytics.';
      setAnalyticsError(msg);
      setAnalytics(null);
    } finally {
      if (!isCancelled?.()) {
        setIsLoadingAnalytics(false);
      }
    }
  }, []);

  const fetchOverview = useCallback(async (repoId: string, refresh: boolean = false, isCancelled?: () => boolean) => {
    setIsLoadingOverview(true);
    setOverviewError(null);
    try {
      const data = await apiClient.getProjectOverview(repoId, refresh);
      if (isCancelled?.() || !isMountedRef.current || activeRepoIdRef.current !== repoId) return;
      setOverview(data);
    } catch (err: any) {
      if (isCancelled?.() || !isMountedRef.current || activeRepoIdRef.current !== repoId) return;
      setOverviewError(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to load hierarchical project overview.'
      );
      setOverview(null);
    } finally {
      if (!isCancelled?.() && isMountedRef.current) {
        setIsLoadingOverview(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!activeRepo || activeRepo.indexing_status !== 'completed') {
      setAnalytics(null);
      setAnalyticsError(null);
      setIsLoadingAnalytics(false);
      setOverview(null);
      setOverviewError(null);
      setIsLoadingOverview(false);
      return;
    }

    let cancelled = false;
    setAnalytics(null);
    setOverview(null);
    fetchAnalytics(activeRepo.repo_id, () => cancelled);
    void fetchOverview(activeRepo.repo_id, false, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [activeRepo?.repo_id, activeRepo?.indexing_status, fetchAnalytics, fetchOverview]);

  const langEntries = analytics
    ? Object.entries(analytics.language_distribution)
    : activeRepo
      ? Object.entries(activeRepo.language_counts)
      : [];

  const totalLangChunks = analytics
    ? Math.max(1, analytics.summary.total_indexed_chunks)
    : 1;

  const totalUniqueFiles = analytics
    ? Math.max(1, analytics.summary.unique_files)
    : 1;

  const languageFileEntries = analytics
    ? Object.keys(analytics.language_file_distribution).length > 0
      ? Object.entries(analytics.language_file_distribution)
      : Object.entries(analytics.language_distribution)
    : [];

  const extensionEntries = analytics
    ? Object.entries(analytics.file_type_distribution)
    : [];

  const symbolDistEntries = analytics
    ? Object.entries(analytics.symbol_distribution)
    : [];

  const maxTopFileChunks = analytics && analytics.top_files.length > 0
    ? Math.max(1, ...analytics.top_files.map((f) => f.chunk_count))
    : 1;

  const totalFilesValue = analytics
    ? analytics.summary.unique_files
    : activeRepo
      ? activeRepo.files_processed
      : 0;

  const totalChunksValue = analytics
    ? analytics.summary.total_indexed_chunks
    : activeRepo
      ? activeRepo.indexed_chunks
      : 0;

  const totalLinesValue =
    analytics && analytics.summary.total_indexed_lines !== null
      ? analytics.summary.total_indexed_lines.toLocaleString()
      : 'N/A';

  const avgChunksValue = analytics
    ? analytics.summary.average_chunks_per_file.toFixed(2)
    : 'N/A';

  return (
    <div className="dashboard-root" style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Workspace Header */}
      <div
        className="glass-card dashboard-header-card"
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '20px',
        }}
      >
        <svg
          className="dashboard-banner-accent"
          viewBox="0 0 800 220"
          preserveAspectRatio="xMaxYMid slice"
          aria-hidden="true"
        >
          <path
            d="M 430 190 C 520 120, 610 175, 790 65"
            stroke="var(--neural-line)"
            strokeWidth="1.5"
            fill="none"
          />
          <path
            d="M 490 210 C 590 140, 670 195, 810 110"
            stroke="var(--neural-line-alt)"
            strokeWidth="1.15"
            strokeDasharray="5 5"
            fill="none"
          />
          <g stroke="var(--neural-line)" strokeWidth="1">
            <line x1="630" y1="68" x2="695" y2="42" />
            <line x1="695" y1="42" x2="755" y2="85" />
            <line x1="755" y1="85" x2="718" y2="145" />
            <line x1="718" y1="145" x2="645" y2="128" />
            <line x1="645" y1="128" x2="630" y2="68" />
            <line x1="630" y1="68" x2="718" y2="145" stroke="var(--neural-line-alt)" />
          </g>
          <circle cx="695" cy="42" r="4" fill="var(--neural-node)" />
          <circle cx="755" cy="85" r="4.5" fill="var(--neural-node-teal)" />
          <circle cx="718" cy="145" r="4" fill="var(--neural-node-alt)" />
          <circle cx="645" cy="128" r="3.5" fill="var(--neural-node)" />
          <circle cx="630" cy="68" r="4" fill="var(--neural-node-teal)" />
        </svg>

        <div style={{ flex: '1 1 280px', minWidth: 0, position: 'relative', zIndex: 1 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap', marginBottom: '6px' }}>
            <span className="status-badge violet">Workspace Intelligence</span>
            {activeRepo && (
              <span
                className={`status-badge ${activeRepo.indexing_status === 'completed'
                    ? 'success'
                    : activeRepo.indexing_status === 'failed'
                      ? 'danger'
                      : 'warning'
                  }`}
              >
                <span className="status-dot"></span>
                {activeRepo.indexing_status.toUpperCase()}
              </span>
            )}
          </div>
          <h2 style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.02em' }}>
            {activeRepo
              ? activeRepo.repo_url.replace('https://github.com/', '')
              : 'Codebase RAG Intelligence Platform'}
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', marginTop: '6px', maxWidth: '660px' }}>
            AST-level symbol parsing, local Sentence Transformers (all-MiniLM-L6-v2, 384-dim), hybrid BM25 + dense RRF retrieval, GroqCloud reasoning, and grounded citations.
          </p>
        </div>

        <div className="dashboard-header-actions" style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', position: 'relative', zIndex: 1 }}>
          <button type="button" onClick={() => onNavigate('analyzer')} className="btn btn-primary">
            <GitPullRequest size={16} />
            Ingest Repository
          </button>
          <button
            type="button"
            onClick={() => onNavigate('chat')}
            className="btn btn-secondary"
            disabled={!isIndexReady}
          >
            <Sparkles size={16} />
            Start AI Chat
          </button>
        </div>
      </div>

      {/* KPI Metrics Grid: Total Files, Total Chunks, Total Lines, Avg Chunks/File */}
      <div className="metrics-grid" style={{ marginBottom: 0 }}>
        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Total Files</span>
            <span className="kpi-icon-chip cyan">
              <FileCode size={15} />
            </span>
          </div>
          <div className="metric-value">{totalFilesValue}</div>
          <div className="metric-meta">
            {activeRepo ? `${activeRepo.total_files_discovered} total scanned` : 'No active repository'}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Total Chunks</span>
            <span className="kpi-icon-chip violet">
              <Layers size={15} />
            </span>
          </div>
          <div className="metric-value">{totalChunksValue}</div>
          <div className="metric-meta">
            {activeRepo ? `${activeRepo.total_chunks} parsed • 384-dim index` : '384-dim local embeddings'}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Total Lines</span>
            <span className="kpi-icon-chip blue">
              <FileText size={15} />
            </span>
          </div>
          <div className="metric-value">{totalLinesValue}</div>
          <div className="metric-meta">
            {analytics
              ? analytics.summary.total_indexed_lines !== null
                ? 'Unique indexed line span'
                : 'Line metadata unavailable'
              : 'Awaiting indexed workspace'}
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-header">
            <span className="metric-label">Avg Chunks / File</span>
            <span className="kpi-icon-chip emerald">
              <Scale size={15} />
            </span>
          </div>
          <div className="metric-value">{avgChunksValue}</div>
          <div className="metric-meta">
            {langEntries.length > 0
              ? `${langEntries.length} active language(s)`
              : 'Strict repo_id isolation'}
          </div>
        </div>
      </div>

      {/* Saved Projects Library */}
      <div className="glass-card" id="saved-projects-section">
        <div className="section-header">
          <div>
            <div className="card-title">
              <FolderGit2 size={18} color="var(--accent-cyan)" />
              Saved Projects
            </div>
            <div className="card-desc">
              Switch between your PostgreSQL-persisted indexed repositories or delete old workspaces and their vectors
            </div>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            {onRefreshProjects && (
              <button
                type="button"
                onClick={onRefreshProjects}
                disabled={isLoadingProjects}
                className="btn btn-secondary"
                style={{ padding: '7px 14px', fontSize: '0.8125rem' }}
              >
                <RefreshCw size={14} className={isLoadingProjects ? 'animate-spin' : ''} />
                Refresh
              </button>
            )}
          </div>
        </div>

        {(projectsError || projectDeleteError) && (
          <div className="alert-banner danger" style={{ marginBottom: '14px' }}>
            <AlertCircle size={16} />
            <div>{projectDeleteError || projectsError}</div>
          </div>
        )}

        {isLoadingProjects && savedProjects.length === 0 ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', color: 'var(--text-secondary)', fontSize: '0.84rem', padding: '12px 0' }}>
            <Loader2 size={16} className="animate-spin" />
            Loading saved projects...
          </div>
        ) : savedProjects.length === 0 ? (
          <div style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', padding: '6px 0' }}>
            No saved projects found for this account yet. Use Repository Analyzer to index a GitHub repository or local folder.
          </div>
        ) : (
          <div className="saved-projects-grid">
            {savedProjects.map((project) => {
              const isSelected = activeRepo?.repo_id === project.repo_id;
              const isDeleting = deletingRepoId === project.repo_id;
              const isConfirming = confirmDeleteRepoId === project.repo_id;
              const statusTone =
                project.indexing_status === 'completed'
                  ? 'success'
                  : project.indexing_status === 'failed'
                    ? 'danger'
                    : 'warning';
              const topLangs = Object.entries(project.language_counts || {}).slice(0, 3);

              return (
                <div
                  key={project.repo_id}
                  className={`saved-project-card ${isSelected ? 'active' : ''}`}
                >
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', flexWrap: 'wrap', marginBottom: '6px' }}>
                      <span className={`status-badge ${statusTone}`} style={{ fontSize: '0.68rem' }}>
                        <span className="status-dot"></span>
                        {project.indexing_status.toUpperCase()}
                      </span>
                      <span className="status-badge cyan" style={{ fontSize: '0.68rem' }}>
                        {project.source_mode === 'local' ? 'Local Folder' : 'GitHub'}
                      </span>
                    </div>

                    <div className="saved-project-title" title={project.repo_url}>
                      {formatSavedProjectLabel(project)}
                    </div>

                    <div style={{ fontSize: '0.73rem', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)', marginTop: '4px', overflowWrap: 'anywhere' }}>
                      {project.repo_id} • {project.files_processed} files • {project.indexed_chunks} chunks • {project.chat_sessions_count} chats
                    </div>

                    {topLangs.length > 0 && (
                      <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginTop: '8px' }}>
                        {topLangs.map(([lang, count]) => (
                          <span key={lang} className="badge badge-neutral" style={{ fontSize: '0.66rem' }}>
                            {lang}: {count}
                          </span>
                        ))}
                      </div>
                    )}

                    {project.updated_at && (
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '8px' }}>
                        Updated {formatShortTimestamp(project.updated_at)}
                      </div>
                    )}
                  </div>

                  <div className="saved-project-actions">
                    <button
                      type="button"
                      className={isSelected ? 'btn btn-secondary' : 'btn btn-primary'}
                      style={{ padding: '7px 12px', fontSize: '0.78rem' }}
                      disabled={isDeleting}
                      onClick={() => {
                        setProjectDeleteError(null);
                        onSelectProject?.(project);
                      }}
                    >
                      <FolderOpen size={14} />
                      {isSelected ? 'Active Workspace' : 'Open Project'}
                    </button>

                    {onDeleteProject && (
                      isConfirming ? (
                        <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                          <button
                            type="button"
                            className="btn btn-secondary"
                            style={{ padding: '6px 10px', fontSize: '0.74rem', borderColor: 'var(--accent-rose)', color: 'var(--accent-rose)' }}
                            disabled={isDeleting}
                            onClick={async () => {
                              setProjectDeleteError(null);
                              try {
                                await onDeleteProject(project.repo_id);
                                setConfirmDeleteRepoId(null);
                              } catch (err: any) {
                                setProjectDeleteError(err?.message || 'Failed to delete saved project.');
                                setConfirmDeleteRepoId(null);
                              }
                            }}
                          >
                            {isDeleting ? <Loader2 size={13} className="animate-spin" /> : 'Confirm Delete'}
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary"
                            style={{ padding: '6px 10px', fontSize: '0.74rem' }}
                            disabled={isDeleting}
                            onClick={() => setConfirmDeleteRepoId(null)}
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-secondary"
                          style={{ padding: '7px 10px', fontSize: '0.78rem', color: 'var(--accent-rose)' }}
                          disabled={isDeleting}
                          aria-label={`Delete project ${project.repo_id}`}
                          onClick={() => {
                            setProjectDeleteError(null);
                            setConfirmDeleteRepoId(project.repo_id);
                          }}
                        >
                          {isDeleting ? <Loader2 size={14} className="animate-spin" /> : <Trash2 size={14} />}
                          Delete
                        </button>
                      )
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Active Repository Overview & Analytics */}
      {activeRepo ? (
        <>
          <div className="glass-card">
            <div className="section-header">
              <div>
                <div className="card-title">
                  <CheckCircle2 size={18} color="var(--accent-emerald)" />
                  Workspace Context & Isolation
                </div>
                <div className="card-desc">Verified metadata scoped strictly to repository ID</div>
              </div>
              <span className="status-badge cyan">
                <ShieldCheck size={13} />
                Isolated: {activeRepo.repo_id}
              </span>
            </div>

            <div
              className="dashboard-responsive-grid"
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
                gap: '14px',
              }}
            >
              <div className="sub-panel">
                <div className="metric-label">Repository URL</div>
                <div
                  style={{
                    fontSize: '0.84rem',
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--accent-cyan)',
                    marginTop: '6px',
                    wordBreak: 'break-all',
                  }}
                >
                  {activeRepo.repo_url}
                </div>
              </div>

              <div className="sub-panel">
                <div className="metric-label">Detected Languages (Files)</div>
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: '8px' }}>
                  {Object.entries(
                    analytics ? analytics.language_file_distribution : activeRepo.language_counts
                  ).map(([lang, count]) => (
                    <span key={lang} className="status-badge cyan">
                      {lang}: {count}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Whole-Project Inventory & Hierarchical Overview (Phase D) */}
          <div className="glass-card">
            <div className="section-header">
              <div>
                <div className="card-title">
                  <BookOpen size={18} color="var(--accent-violet)" />
                  Project Architecture & Hierarchical Summary
                </div>
                <div className="card-desc">
                  Inventory, module hierarchy, verified tech stack, and entry points from indexed repository evidence
                </div>
              </div>
              {activeRepo && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: '5px 10px', fontSize: '0.75rem' }}
                  onClick={() => void fetchOverview(activeRepo.repo_id, true)}
                  disabled={isLoadingOverview}
                >
                  <RefreshCw size={13} className={isLoadingOverview ? 'animate-spin' : ''} />
                  Refresh Overview
                </button>
              )}
            </div>

            {isLoadingOverview && (
              <div className="loading-state" style={{ justifyContent: 'flex-start', padding: '12px 0' }}>
                <Loader2 size={16} className="animate-spin" color="var(--accent-cyan)" />
                <span>Building hierarchical repository overview...</span>
              </div>
            )}

            {overviewError && !isLoadingOverview && (
              <div className="alert-banner warning">
                <span>{overviewError}</span>
              </div>
            )}

            {overview && !isLoadingOverview && !overviewError && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div
                  className="dashboard-responsive-grid"
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
                    gap: '14px',
                  }}
                >
                  <div className="sub-panel">
                    <div className="metric-label">Project Purpose</div>
                    <p style={{ fontSize: '0.82rem', color: 'var(--text-primary)', marginTop: '6px', lineHeight: 1.55 }}>
                      {overview.project_purpose}
                    </p>
                  </div>
                  <div className="sub-panel">
                    <div className="metric-label">Architecture Overview</div>
                    <p style={{ fontSize: '0.82rem', color: 'var(--text-primary)', marginTop: '6px', lineHeight: 1.55 }}>
                      {overview.architecture_overview}
                    </p>
                  </div>
                </div>

                <div
                  className="dashboard-responsive-grid"
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
                    gap: '12px',
                  }}
                >
                  <div className="sub-panel">
                    <div className="metric-label">Entry Points & Manifests</div>
                    <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: '6px', fontFamily: 'var(--font-mono)' }}>
                      {overview.inventory.entry_points.length > 0
                        ? overview.inventory.entry_points.slice(0, 5).join(', ')
                        : 'No standard entry point detected'}
                    </div>
                    {overview.inventory.dependency_manifests.length > 0 && (
                      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                        Manifests: {overview.inventory.dependency_manifests.slice(0, 4).join(', ')}
                      </div>
                    )}
                  </div>

                  <div className="sub-panel">
                    <div className="metric-label">Verified Tech Stack</div>
                    <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginTop: '6px' }}>
                      {[...overview.frontend_technologies, ...overview.backend_technologies, ...overview.database_technologies].length > 0 ? (
                        [...overview.frontend_technologies, ...overview.backend_technologies, ...overview.database_technologies].map((t) => (
                          <span key={t} className="status-badge violet">
                            {t}
                          </span>
                        ))
                      ) : (
                        <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                          Could not verify framework packages
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {overview.module_summaries.length > 0 && (
                  <div className="sub-panel">
                    <div className="metric-label" style={{ marginBottom: '8px' }}>
                      Main Modules ({overview.module_summaries.length})
                    </div>
                    <div className="dashboard-responsive-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: '10px' }}>
                      {overview.module_summaries.slice(0, 6).map((mod) => (
                        <div
                          key={mod.module_path}
                          style={{
                            padding: '10px 12px',
                            borderRadius: '8px',
                            background: 'var(--bg-glass-strong)',
                            border: '1px solid var(--border-subtle)',
                            boxShadow: 'var(--shadow-sm)',
                          }}
                        >
                          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem', fontWeight: 600, color: 'var(--accent-cyan)' }}>
                            {mod.module_path} ({mod.file_count} files)
                          </div>
                          <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '4px', lineHeight: 1.45 }}>
                            {mod.summary}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {overview.limitations.length > 0 && (
                  <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                    Note: {overview.limitations.join(' ')}
                  </div>
                )}
              </div>
            )}
          </div>

          {isLoadingAnalytics && (
            <div className="glass-card loading-state" style={{ justifyContent: 'flex-start' }}>
              <Loader2 size={18} className="animate-spin" color="var(--accent-cyan)" />
              <span>Loading repository analytics from ChromaDB...</span>
            </div>
          )}

          {analyticsError && !isLoadingAnalytics && (
            <div className="alert-banner error">
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <AlertCircle size={18} />
                <span>{analyticsError}</span>
              </div>
              <button
                type="button"
                onClick={() => void fetchAnalytics(activeRepo.repo_id)}
                className="btn btn-secondary"
                style={{ padding: '6px 12px', fontSize: '0.8125rem' }}
              >
                <RefreshCw size={14} />
                Retry
              </button>
            </div>
          )}

          {analytics && !isLoadingAnalytics && !analyticsError && (
            <>
              {analytics.summary.total_indexed_chunks === 0 ? (
                <div className="glass-card empty-state">
                  <AlertCircle size={28} color="var(--accent-amber)" style={{ margin: '0 auto 10px' }} />
                  <div style={{ fontSize: '0.9375rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    No Indexed Chunks Found
                  </div>
                  <div style={{ marginTop: '4px' }}>
                    This repository currently has 0 indexed chunks in ChromaDB.
                  </div>
                </div>
              ) : (
                <>
                  {/* Primary Analytics Visual Grid (Desktop: 2 columns; Tablet/Mobile: 1 column) */}
                  <div className="dashboard-analytics-grid">
                    {/* A. Language Distribution — Horizontal Bar Chart */}
                    <div className="glass-card dashboard-viz-card">
                      <div className="section-header" style={{ marginBottom: '16px' }}>
                        <div>
                          <div className="card-title">
                            <BarChart3 size={18} color="var(--accent-cyan)" />
                            Language Distribution
                          </div>
                          <div className="card-desc">
                            File share and indexed chunks across {languageFileEntries.length}{' '}
                            {languageFileEntries.length === 1 ? 'language' : 'languages'}
                          </div>
                        </div>
                        <span className="status-badge cyan" style={{ fontFamily: 'var(--font-mono)' }}>
                          {analytics.summary.unique_files} files
                        </span>
                      </div>

                      {languageFileEntries.length === 0 ? (
                        <div className="empty-state">
                          No language metadata available for indexed chunks.
                        </div>
                      ) : (
                        <>
                          {/* Stacked Composition Summary Strip */}
                          <div className="chart-stacked-bar" style={{ marginBottom: '16px' }}>
                            {languageFileEntries.map(([lang, count], idx) => {
                              const usingFiles = Object.keys(analytics.language_file_distribution).length > 0;
                              const denom = usingFiles ? totalUniqueFiles : totalLangChunks;
                              const pct = (count / denom) * 100;
                              if (pct <= 0) return null;
                              return (
                                <div
                                  key={lang}
                                  className="chart-stacked-segment"
                                  title={`${lang}: ${count} ${usingFiles ? 'files' : 'chunks'} (${Math.round(pct)}%)`}
                                  style={{
                                    width: `${pct}%`,
                                    background: getLanguageColor(lang, idx),
                                  }}
                                />
                              );
                            })}
                          </div>

                          {/* Horizontal Bar Rows */}
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', marginBottom: '16px' }}>
                            {languageFileEntries.map(([lang, rawCount], idx) => {
                              const hasFileDist = Object.keys(analytics.language_file_distribution).length > 0;
                              const fileCount = hasFileDist
                                ? rawCount
                                : analytics.language_file_distribution[lang] ?? 0;
                              const chunkCount = analytics.language_distribution[lang] ?? (hasFileDist ? 0 : rawCount);
                              const barPct = hasFileDist
                                ? Math.round((fileCount / totalUniqueFiles) * 100)
                                : Math.round((chunkCount / totalLangChunks) * 100);
                              const chunkPct = Math.round((chunkCount / totalLangChunks) * 100);
                              const barColor = getLanguageColor(lang, idx);

                              return (
                                <div key={lang}>
                                  <div
                                    style={{
                                      display: 'flex',
                                      justifyContent: 'space-between',
                                      alignItems: 'center',
                                      gap: '8px',
                                      fontSize: '0.825rem',
                                      marginBottom: '6px',
                                      flexWrap: 'wrap',
                                    }}
                                  >
                                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', color: 'var(--text-primary)', fontWeight: 600 }}>
                                      <span
                                        style={{
                                          width: '9px',
                                          height: '9px',
                                          borderRadius: '50%',
                                          backgroundColor: barColor,
                                          flexShrink: 0,
                                        }}
                                      />
                                      {lang}
                                    </span>
                                    <span
                                      style={{
                                        fontSize: '0.78rem',
                                        color: 'var(--text-secondary)',
                                        fontFamily: 'var(--font-mono)',
                                        fontVariantNumeric: 'tabular-nums',
                                      }}
                                    >
                                      <strong style={{ color: 'var(--text-primary)' }}>
                                        {hasFileDist ? `${fileCount} ${fileCount === 1 ? 'file' : 'files'}` : `${chunkCount} chunks`}
                                      </strong>{' '}
                                      ({barPct}%){hasFileDist ? ` • ${chunkCount} chunks (${chunkPct}%)` : ''}
                                    </span>
                                  </div>
                                  <div className="bar-track" style={{ height: '10px' }}>
                                    <div
                                      className="bar-fill"
                                      style={{
                                        width: `${Math.max(rawCount > 0 ? 3 : 0, barPct)}%`,
                                        background: barColor,
                                      }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>

                          <div className="chart-axis-scale">
                            <span>0%</span>
                            <span>25%</span>
                            <span>50%</span>
                            <span>75%</span>
                            <span>100%</span>
                          </div>
                        </>
                      )}
                    </div>

                    {/* B. File Extension Distribution — Compact Bar Table */}
                    <div className="glass-card dashboard-viz-card">
                      <div className="section-header" style={{ marginBottom: '16px' }}>
                        <div>
                          <div className="card-title">
                            <FileCode size={18} color="var(--accent-violet)" />
                            File Extension Distribution
                          </div>
                          <div className="card-desc">Indexed file types grouped by normalized extension</div>
                        </div>
                        <span className="status-badge violet" style={{ fontFamily: 'var(--font-mono)' }}>
                          {extensionEntries.length} {extensionEntries.length === 1 ? 'type' : 'types'}
                        </span>
                      </div>

                      {extensionEntries.length === 0 ? (
                        <div className="empty-state">
                          No file extension distribution returned for this repository.
                        </div>
                      ) : (
                        <div style={{ width: '100%', overflowX: 'auto' }}>
                          <table className="data-table analytics-ext-table">
                            <thead>
                              <tr>
                                <th>Extension</th>
                                <th className="analytics-ext-col-bar">Proportion</th>
                                <th className="analytics-ext-col-num">Files</th>
                                <th className="analytics-ext-col-num">Share</th>
                              </tr>
                            </thead>
                            <tbody>
                              {extensionEntries.map(([ext, count], idx) => {
                                const extPct = Math.round((count / totalUniqueFiles) * 100);
                                const extColor = CHART_PALETTE[idx % CHART_PALETTE.length];
                                return (
                                  <tr key={ext}>
                                    <td>
                                      <span
                                        className="status-badge cyan"
                                        style={{ fontFamily: 'var(--font-mono)', fontSize: '0.74rem' }}
                                      >
                                        {ext}
                                      </span>
                                    </td>
                                    <td className="analytics-ext-col-bar">
                                      <div className="bar-track" style={{ height: '8px' }}>
                                        <div
                                          className="bar-fill"
                                          style={{
                                            width: `${Math.max(count > 0 ? 4 : 0, extPct)}%`,
                                            background: extColor,
                                          }}
                                        />
                                      </div>
                                    </td>
                                    <td className="analytics-ext-col-num" style={{ fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                                      {count}
                                    </td>
                                    <td className="analytics-ext-col-num" style={{ color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
                                      {extPct}%
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>

                    {/* C. Symbol Analytics — Grouped AST Definitions & Chunk Breakdown */}
                    <div className="glass-card dashboard-viz-card">
                      <div className="section-header" style={{ marginBottom: '16px' }}>
                        <div>
                          <div className="card-title">
                            <Braces size={18} color="var(--accent-violet)" />
                            Symbol Analytics
                          </div>
                          <div className="card-desc">Unique AST symbol definitions vs. indexed chunk types</div>
                        </div>
                      </div>

                      {/* Grouped Symbol Metric Tiles */}
                      <div
                        className="dashboard-subtiles-grid"
                        style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
                          gap: '12px',
                        }}
                      >
                        {[
                          { label: 'Functions', sub: 'Unique named defs', value: analytics.symbol_counts.functions, accent: 'var(--accent-cyan)' },
                          { label: 'Classes', sub: 'Unique class defs', value: analytics.symbol_counts.classes, accent: 'var(--accent-violet)' },
                          { label: 'Methods', sub: 'Unique class methods', value: analytics.symbol_counts.methods, accent: 'var(--accent-blue)' },
                          { label: 'Code Blocks', sub: 'Block & text chunks', value: analytics.symbol_counts.blocks, accent: 'var(--accent-emerald)' },
                        ].map((item) => (
                          <div
                            key={item.label}
                            className="kpi-tile"
                            style={{ borderLeft: `3px solid ${item.accent}` }}
                          >
                            <div className="metric-label">{item.label}</div>
                            <div
                              style={{
                                fontSize: '1.3rem',
                                fontWeight: 700,
                                color: 'var(--text-primary)',
                                marginTop: '4px',
                                fontFamily: 'var(--font-mono)',
                                fontVariantNumeric: 'tabular-nums',
                              }}
                            >
                              {item.value}
                            </div>
                            <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                              {item.sub}
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Named AST Symbol Ratio Bars */}
                      {(() => {
                        const namedTotal =
                          analytics.symbol_counts.functions +
                          analytics.symbol_counts.classes +
                          analytics.symbol_counts.methods;
                        return (
                          <div className="sub-panel" style={{ marginTop: '16px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                              <span className="metric-label">Named AST Definitions</span>
                              <span style={{ fontSize: '0.78rem', fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', fontWeight: 600 }}>
                                {namedTotal} total
                              </span>
                            </div>

                            {namedTotal === 0 ? (
                              <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                                No named AST functions, classes, or methods extracted; chunks are stored as code blocks.
                              </div>
                            ) : (
                              [
                                { name: 'Functions', count: analytics.symbol_counts.functions, color: 'var(--accent-cyan)' },
                                { name: 'Classes', count: analytics.symbol_counts.classes, color: 'var(--accent-violet)' },
                                { name: 'Methods', count: analytics.symbol_counts.methods, color: 'var(--accent-blue)' },
                              ].map((row) => {
                                const pct = Math.round((row.count / namedTotal) * 100);
                                return (
                                  <div key={row.name}>
                                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                                      <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{row.name}</span>
                                      <span style={{ color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
                                        {row.count} ({pct}%)
                                      </span>
                                    </div>
                                    <div className="bar-track" style={{ height: '7px' }}>
                                      <div
                                        className="bar-fill"
                                        style={{
                                          width: `${row.count > 0 ? Math.max(4, pct) : 0}%`,
                                          background: row.color,
                                        }}
                                      />
                                    </div>
                                  </div>
                                );
                              })
                            )}
                          </div>
                        );
                      })()}

                      {/* Chunk Distribution by symbol_type */}
                      {symbolDistEntries.length > 0 && (
                        <div style={{ marginTop: '16px', paddingTop: '14px', borderTop: '1px solid var(--border-subtle)' }}>
                          <div className="metric-label" style={{ marginBottom: '8px' }}>
                            Chunk Breakdown by Type
                          </div>
                          <div className="chart-stacked-bar" style={{ height: '8px', marginBottom: '10px' }}>
                            {symbolDistEntries.map(([stype, cnt], idx) => {
                              const pct = (cnt / totalLangChunks) * 100;
                              if (pct <= 0) return null;
                              return (
                                <div
                                  key={stype}
                                  className="chart-stacked-segment"
                                  title={`${stype}: ${cnt} chunks (${Math.round(pct)}%)`}
                                  style={{
                                    width: `${pct}%`,
                                    background: CHART_PALETTE[idx % CHART_PALETTE.length],
                                  }}
                                />
                              );
                            })}
                          </div>
                          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                            {symbolDistEntries.map(([stype, cnt]) => {
                              const pct = Math.round((cnt / totalLangChunks) * 100);
                              return (
                                <span key={stype} className="status-badge violet" style={{ fontFamily: 'var(--font-mono)' }}>
                                  {stype}: {cnt} ({pct}%)
                                </span>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>

                    {/* D. Notebook vs. Source Code Breakdown */}
                    <div className="glass-card dashboard-viz-card">
                      <div className="section-header" style={{ marginBottom: '16px' }}>
                        <div>
                          <div className="card-title">
                            <BookOpen size={18} color="var(--accent-cyan)" />
                            Notebooks vs. Source Code
                          </div>
                          <div className="card-desc">Jupyter (.ipynb) coverage and cell distribution</div>
                        </div>
                        <span className="status-badge cyan" style={{ fontFamily: 'var(--font-mono)' }}>
                          {analytics.notebook_statistics.notebook_files} nb / {analytics.notebook_statistics.source_files} src
                        </span>
                      </div>

                      {(() => {
                        const nb = analytics.notebook_statistics;
                        const totalAssetFiles = Math.max(1, nb.notebook_files + nb.source_files);
                        const totalAssetChunks = Math.max(1, nb.notebook_chunks + nb.source_chunks);
                        const nbFilePct = Math.round((nb.notebook_files / totalAssetFiles) * 100);
                        const srcFilePct = 100 - nbFilePct;
                        const nbChunkPct = Math.round((nb.notebook_chunks / totalAssetChunks) * 100);
                        const srcChunkPct = 100 - nbChunkPct;
                        const totalCells = nb.notebook_code_cells + nb.notebook_markdown_cells;
                        const codeCellPct = totalCells > 0 ? Math.round((nb.notebook_code_cells / totalCells) * 100) : 0;
                        const mdCellPct = totalCells > 0 ? 100 - codeCellPct : 0;

                        return (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                            {/* Dual Split Composition Bars */}
                            <div className="sub-panel" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                              <div>
                                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '6px', flexWrap: 'wrap', gap: '6px' }}>
                                  <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>Files Split</span>
                                  <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                                    Source {nb.source_files} ({srcFilePct}%) • Notebooks {nb.notebook_files} ({nbFilePct}%)
                                  </span>
                                </div>
                                <div className="chart-stacked-bar">
                                  {nb.source_files > 0 && (
                                    <div
                                      className="chart-stacked-segment"
                                      style={{ width: `${srcFilePct}%`, background: 'var(--accent-cyan)' }}
                                    />
                                  )}
                                  {nb.notebook_files > 0 && (
                                    <div
                                      className="chart-stacked-segment"
                                      style={{ width: `${nbFilePct}%`, background: 'var(--accent-amber)' }}
                                    />
                                  )}
                                </div>
                              </div>

                              <div>
                                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '6px', flexWrap: 'wrap', gap: '6px' }}>
                                  <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>Chunks Split</span>
                                  <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                                    Source {nb.source_chunks} ({srcChunkPct}%) • Notebooks {nb.notebook_chunks} ({nbChunkPct}%)
                                  </span>
                                </div>
                                <div className="chart-stacked-bar">
                                  {nb.source_chunks > 0 && (
                                    <div
                                      className="chart-stacked-segment"
                                      style={{ width: `${srcChunkPct}%`, background: 'var(--accent-violet)' }}
                                    />
                                  )}
                                  {nb.notebook_chunks > 0 && (
                                    <div
                                      className="chart-stacked-segment"
                                      style={{ width: `${nbChunkPct}%`, background: 'var(--accent-amber)' }}
                                    />
                                  )}
                                </div>
                              </div>
                            </div>

                            {/* 4 Analytical Sub-Tiles */}
                            <div
                              className="dashboard-subtiles-grid"
                              style={{
                                display: 'grid',
                                gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
                                gap: '12px',
                              }}
                            >
                              <div className="kpi-tile">
                                <div className="metric-label">Notebook Files</div>
                                <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--accent-amber)', marginTop: '4px', fontFamily: 'var(--font-mono)' }}>
                                  {nb.notebook_files}
                                </div>
                                <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                                  {nb.notebook_chunks} indexed chunks
                                </div>
                              </div>

                              <div className="kpi-tile">
                                <div className="metric-label">Source Files</div>
                                <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--accent-cyan)', marginTop: '4px', fontFamily: 'var(--font-mono)' }}>
                                  {nb.source_files}
                                </div>
                                <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                                  {nb.source_chunks} indexed chunks
                                </div>
                              </div>

                              <div className="kpi-tile">
                                <div className="metric-label">Code Cells</div>
                                <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '4px', fontFamily: 'var(--font-mono)' }}>
                                  {nb.notebook_code_cells}
                                </div>
                                <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                                  {totalCells > 0 ? `${codeCellPct}% of notebook cells` : 'No notebook cells'}
                                </div>
                              </div>

                              <div className="kpi-tile">
                                <div className="metric-label">Markdown Cells</div>
                                <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '4px', fontFamily: 'var(--font-mono)' }}>
                                  {nb.notebook_markdown_cells}
                                </div>
                                <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                                  {totalCells > 0 ? `${mdCellPct}% of notebook cells` : 'No notebook cells'}
                                </div>
                              </div>
                            </div>

                            {nb.notebook_files === 0 && (
                              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                                No Jupyter notebook (.ipynb) files indexed — 100% standard source code files.
                              </div>
                            )}
                          </div>
                        );
                      })()}
                    </div>
                  </div>

                  {/* E. Top 10 Indexed Files Data Table (Full Width) */}
                  <div className="glass-card" style={{ minWidth: 0 }}>
                    <div className="section-header">
                      <div>
                        <div className="card-title">
                          <Layers size={18} color="var(--accent-emerald)" />
                          Top {analytics.top_files.length} Indexed Files
                        </div>
                        <div className="card-desc">Ranked by indexed chunk count in ChromaDB</div>
                      </div>
                      <span className="status-badge success" style={{ fontFamily: 'var(--font-mono)' }}>
                        {analytics.summary.total_indexed_chunks} total chunks
                      </span>
                    </div>

                    {analytics.top_files.length === 0 ? (
                      <div className="empty-state">No file chunk metrics available.</div>
                    ) : (
                      <div style={{ overflowX: 'auto' }}>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th style={{ width: '48px' }}>#</th>
                              <th>File Path</th>
                              <th>Language</th>
                              <th style={{ textAlign: 'right' }}>Chunks</th>
                              <th style={{ textAlign: 'right' }}>Indexed Lines</th>
                              <th style={{ width: '165px' }}>Relative Density</th>
                            </tr>
                          </thead>
                          <tbody>
                            {analytics.top_files.map((file, idx) => {
                              const barPct = Math.round((file.chunk_count / maxTopFileChunks) * 100);
                              const repoSharePct = ((file.chunk_count / totalLangChunks) * 100).toFixed(1);
                              return (
                                <tr key={file.file_path}>
                                  <td style={{ fontFamily: 'var(--font-mono)', fontWeight: idx < 3 ? 700 : 500, color: idx < 3 ? 'var(--accent-violet)' : 'var(--text-muted)' }}>
                                    {idx + 1}
                                  </td>
                                  <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)', fontWeight: 500, wordBreak: 'break-all' }}>
                                    {file.file_path}
                                  </td>
                                  <td>
                                    <span className="status-badge violet" style={{ fontSize: '0.7rem' }}>
                                      {file.language}
                                    </span>
                                  </td>
                                  <td style={{ textAlign: 'right', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                                    {file.chunk_count}
                                  </td>
                                  <td style={{ textAlign: 'right', color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
                                    {file.indexed_lines !== null && file.indexed_lines !== undefined
                                      ? file.indexed_lines
                                      : 'N/A'}
                                  </td>
                                  <td>
                                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                                      <div className="bar-track" style={{ height: '7px', flex: 1 }}>
                                        <div
                                          className="bar-fill"
                                          style={{
                                            width: `${Math.max(6, barPct)}%`,
                                            background: 'linear-gradient(90deg, var(--accent-cyan), var(--accent-violet))',
                                          }}
                                        />
                                      </div>
                                      <span style={{ fontSize: '0.72rem', fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', minWidth: '38px', textAlign: 'right' }}>
                                        {repoSharePct}%
                                      </span>
                                    </div>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {analytics.missing_metrics.length > 0 && (
                      <div style={{ marginTop: '12px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                        Unavailable metadata: {analytics.missing_metrics.join(', ')}
                      </div>
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </>
      ) : (
        <div className="glass-card empty-state" style={{ padding: '44px 24px' }}>
          <GitPullRequest size={36} color="var(--text-muted)" style={{ margin: '0 auto 12px' }} />
          <h3 style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)' }}>
            No Active Repository Loaded
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.84rem', maxWidth: '440px', margin: '6px auto 16px' }}>
            Ingest a GitHub repository in Repository Analyzer to unlock workspace analytics, dependency graphs, AI Chat, and code reviews.
          </p>
          <button type="button" onClick={() => onNavigate('analyzer')} className="btn btn-primary">
            Open Repository Analyzer
            <ArrowRight size={16} />
          </button>
        </div>
      )}

      {/* RAG Evaluation & Runtime Telemetry Section */}
      <div
        id="rag-evaluation-section"
        ref={evalSectionRef}
        className="glass-card"
        style={{
          borderColor: focusSection === 'evaluation' ? 'var(--border-violet)' : undefined,
        }}
      >
        <div className="section-header">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap', marginBottom: '4px' }}>
              <span className="status-badge violet">AI Quality & Telemetry</span>
            </div>
            <div className="card-title">
              <Gauge size={18} color="var(--accent-violet)" />
              RAG Evaluation & Runtime Telemetry
            </div>
            <div className="card-desc">
              {activeRepo
                ? `Persisted runtime chat telemetry and on-demand retrieval benchmarks for ${activeRepo.repo_id}`
                : 'Global saved runtime telemetry across queried repositories'}
            </div>
          </div>
          <button
            type="button"
            onClick={() => void fetchEvalMetrics(activeRepo?.repo_id)}
            className="btn btn-secondary"
            disabled={isLoadingEvalMetrics}
            style={{ padding: '7px 14px', fontSize: '0.8125rem' }}
          >
            <RefreshCw size={14} className={isLoadingEvalMetrics ? 'animate-spin' : ''} />
            Refresh Telemetry
          </button>
        </div>

        {/* 1. Saved Runtime Telemetry */}
        <div style={{ marginBottom: '22px' }}>
          <div className="metric-label" style={{ marginBottom: '10px' }}>
            Saved Runtime Telemetry (GET /api/eval/metrics)
          </div>

          {isLoadingEvalMetrics ? (
            <div className="loading-state" style={{ justifyContent: 'flex-start', padding: '14px 16px' }}>
              <Loader2 size={16} className="animate-spin" color="var(--accent-violet)" />
              <span>Loading saved evaluation telemetry...</span>
            </div>
          ) : evalMetricsError ? (
            <div className="alert-banner error">
              <span>{evalMetricsError}</span>
              <button
                type="button"
                onClick={() => void fetchEvalMetrics(activeRepo?.repo_id)}
                className="btn btn-secondary"
                style={{ padding: '5px 10px', fontSize: '0.75rem' }}
              >
                <RefreshCw size={12} />
                Retry
              </button>
            </div>
          ) : !evalMetrics || evalMetrics.total_queries === 0 ? (
            <div className="empty-state" style={{ textAlign: 'left', padding: '16px' }}>
              No saved runtime telemetry recorded yet{activeRepo ? ` for ${activeRepo.repo_id}` : ''}. Ask questions in AI Chat to record live latency and citation coverage metrics.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div
                className="dashboard-kpi-grid"
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
                  gap: '10px',
                }}
              >
                {[
                  { label: 'Recorded Queries', value: evalMetrics.total_queries, accent: 'var(--chart-cyan)' },
                  { label: 'Avg Citation Coverage', value: `${Math.round(evalMetrics.avg_citation_coverage * 100)}%`, accent: 'var(--chart-emerald)' },
                  { label: 'Cited Answer Rate', value: `${Math.round(evalMetrics.cited_answer_rate * 100)}%`, accent: 'var(--chart-violet)' },
                  { label: 'Insufficient Evidence', value: `${Math.round(evalMetrics.insufficient_evidence_rate * 100)}%`, accent: 'var(--chart-amber)' },
                  { label: 'Retrieval Latency', value: `${evalMetrics.avg_retrieval_latency_ms} ms`, accent: 'var(--chart-blue)' },
                  { label: 'Total Latency', value: `${evalMetrics.avg_total_latency_ms} ms`, accent: 'var(--chart-indigo)' },
                ].map((m) => (
                  <div key={m.label} className="kpi-tile" style={{ borderLeft: `3px solid ${m.accent}` }}>
                    <div className="metric-label" style={{ fontSize: '0.68rem' }}>
                      {m.label}
                    </div>
                    <div style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '4px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                      {m.value}
                    </div>
                  </div>
                ))}
              </div>
              {Object.keys(evalMetrics.search_mode_breakdown).length > 0 && (
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                  {Object.entries(evalMetrics.search_mode_breakdown).map(([mode, cnt]) => (
                    <span key={mode} className="status-badge violet">
                      {mode}: {cnt}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* 2. Fresh Retrieval Evaluation Runner */}
        <div style={{ paddingTop: '18px', borderTop: '1px solid var(--border-subtle)' }}>
          <div className="metric-label" style={{ marginBottom: '12px' }}>
            Fresh Retrieval Evaluation Runner (POST /api/eval/run)
          </div>

          {!isIndexReady ? (
            <div style={{ fontSize: '0.8125rem', color: 'var(--text-muted)' }}>
              Ingest and index a repository first to run retrieval benchmarks.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div
                className="dashboard-eval-form-grid"
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
                  gap: '12px',
                  alignItems: 'end',
                }}
              >
                <div className="form-group" style={{ margin: 0 }}>
                  <label className="input-label" htmlFor="eval-query-input">
                    Evaluation Query
                  </label>
                  <input
                    id="eval-query-input"
                    type="text"
                    className={`input-field ${evalValidationError ? 'error' : ''}`}
                    placeholder="e.g. Where is KNN implemented?"
                    value={evalQueryInput}
                    onChange={(e) => {
                      setEvalQueryInput(e.target.value);
                      if (evalValidationError) setEvalValidationError(null);
                    }}
                    disabled={isRunningEval}
                  />
                </div>

                <div className="form-group" style={{ margin: 0 }}>
                  <label className="input-label" htmlFor="eval-files-input">
                    Expected File Paths (comma-separated, optional)
                  </label>
                  <input
                    id="eval-files-input"
                    type="text"
                    className="input-field"
                    placeholder="e.g. ML_From_Scratch/KNN/KNN.py"
                    value={evalFilesInput}
                    onChange={(e) => setEvalFilesInput(e.target.value)}
                    disabled={isRunningEval}
                  />
                </div>

                <div className="form-group" style={{ margin: 0 }}>
                  <label className="input-label" htmlFor="eval-symbols-input">
                    Expected Symbols (optional)
                  </label>
                  <input
                    id="eval-symbols-input"
                    type="text"
                    className="input-field"
                    placeholder="e.g. KNN, fit"
                    value={evalSymbolsInput}
                    onChange={(e) => setEvalSymbolsInput(e.target.value)}
                    disabled={isRunningEval}
                  />
                </div>

                <div className="dashboard-eval-inline" style={{ display: 'flex', gap: '8px', alignItems: 'end' }}>
                  <div className="form-group" style={{ margin: 0, flex: 1 }}>
                    <label className="input-label" htmlFor="eval-mode-select">
                      Mode
                    </label>
                    <select
                      id="eval-mode-select"
                      className="input-field"
                      value={evalSearchMode}
                      onChange={(e) => setEvalSearchMode(e.target.value as SearchMode)}
                      disabled={isRunningEval}
                    >
                      <option value="hybrid">hybrid</option>
                      <option value="semantic">semantic</option>
                    </select>
                  </div>

                  <div className="form-group" style={{ margin: 0, width: '78px' }}>
                    <label className="input-label" htmlFor="eval-topk-input">
                      Top-K
                    </label>
                    <input
                      id="eval-topk-input"
                      type="number"
                      min={1}
                      max={20}
                      className="input-field"
                      value={evalTopK}
                      onChange={(e) => setEvalTopK(Math.min(20, Math.max(1, Number(e.target.value) || 5)))}
                      disabled={isRunningEval}
                    />
                  </div>
                </div>
              </div>

              {evalValidationError && <span className="form-error">{evalValidationError}</span>}

              <div>
                <button
                  type="button"
                  onClick={() => void handleRunEvaluation()}
                  className="btn btn-primary"
                  disabled={isRunningEval || !evalQueryInput.trim()}
                >
                  {isRunningEval ? (
                    <>
                      <Loader2 size={16} className="animate-spin" />
                      Running Evaluation...
                    </>
                  ) : (
                    <>
                      <Play size={16} />
                      Run Evaluation
                    </>
                  )}
                </button>
              </div>

              {evalRunError && !isRunningEval && (
                <div className="alert-banner error">
                  <span>{evalRunError}</span>
                  <button
                    type="button"
                    onClick={() => void handleRunEvaluation()}
                    className="btn btn-secondary"
                    style={{ padding: '5px 10px', fontSize: '0.75rem' }}
                  >
                    <RefreshCw size={12} />
                    Retry
                  </button>
                </div>
              )}

              {evalRunResult && evalRunResult.repository_id === activeRepo?.repo_id && !isRunningEval && (
                <div className="sub-panel" style={{ display: 'flex', flexDirection: 'column', gap: '12px', borderColor: 'var(--border-violet)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                    <span style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--accent-violet)' }}>
                      Fresh Evaluation Results ({evalRunResult.search_mode}, top_k={evalRunResult.top_k})
                    </span>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      Ground truth labels: {evalRunResult.summary.evaluated_with_ground_truth} / {evalRunResult.summary.total_examples}
                    </span>
                  </div>

                  <div
                    className="dashboard-kpi-grid"
                    style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
                      gap: '8px',
                    }}
                  >
                    {[
                      {
                        label: 'Precision@K',
                        value:
                          evalRunResult.summary.precision_at_k !== null &&
                            evalRunResult.summary.precision_at_k !== undefined
                            ? evalRunResult.summary.precision_at_k.toFixed(2)
                            : 'N/A',
                      },
                      {
                        label: 'Recall@K',
                        value:
                          evalRunResult.summary.recall_at_k !== null &&
                            evalRunResult.summary.recall_at_k !== undefined
                            ? evalRunResult.summary.recall_at_k.toFixed(2)
                            : 'N/A',
                      },
                      {
                        label: 'MRR',
                        value:
                          evalRunResult.summary.mrr !== null &&
                            evalRunResult.summary.mrr !== undefined
                            ? evalRunResult.summary.mrr.toFixed(2)
                            : 'N/A',
                      },
                      {
                        label: 'Symbol Hit Rate',
                        value:
                          evalRunResult.summary.symbol_hit_rate !== null &&
                            evalRunResult.summary.symbol_hit_rate !== undefined
                            ? `${Math.round(evalRunResult.summary.symbol_hit_rate * 100)}%`
                            : 'N/A',
                      },
                      {
                        label: 'Latency',
                        value: `${evalRunResult.summary.avg_retrieval_latency_ms} ms`,
                      },
                    ].map((stat) => (
                      <div key={stat.label} style={{ background: 'var(--bg-glass-strong)', border: '1px solid var(--border-subtle)', boxShadow: 'var(--shadow-sm)', padding: '10px 12px', borderRadius: '8px' }}>
                        <div className="metric-label" style={{ fontSize: '0.66rem' }}>{stat.label}</div>
                        <div style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                          {stat.value}
                        </div>
                      </div>
                    ))}
                  </div>

                  {evalRunResult.results.map((item, idx) => (
                    <div
                      key={idx}
                      style={{
                        background: 'var(--bg-glass-strong)',
                        border: '1px solid var(--border-subtle)',
                        boxShadow: 'var(--shadow-sm)',
                        borderRadius: '8px',
                        padding: '10px 12px',
                        fontSize: '0.78rem',
                      }}
                    >
                      <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                        Query: {item.query}
                      </div>
                      <div style={{ color: 'var(--text-secondary)', marginTop: '4px', fontFamily: 'var(--font-mono)', wordBreak: 'break-all' }}>
                        Retrieved ({item.retrieved_count}): {item.retrieved_files.join(', ') || 'None'}
                      </div>
                    </div>
                  ))}

                  {evalRunResult.limitations.length > 0 && (
                    <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                      Limitations: {evalRunResult.limitations.join(' ')}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
