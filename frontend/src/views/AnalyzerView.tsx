import React, { useEffect, useRef, useState } from 'react';
import {
  GitBranch,
  Search,
  CheckCircle2,
  AlertCircle,
  Loader2,
  RefreshCw,
  Check,
  XCircle,
  Info,
} from 'lucide-react';
import { IngestionStage, IngestionStatusResponse, IngestionSummary } from '../types';
import { apiClient, ApiError } from '../api/client';

export const ACTIVE_INGEST_STORAGE_KEY = 'codebase-rag-active-ingestion';
const POLL_INTERVAL_MS = 1500;

export interface PersistedIngestionJob {
  repo_id: string;
  repo_url: string;
}

/**
 * Extract an active repository job ID from a backend HTTP 409 detail string,
 * e.g. "Ingestion is already in progress for '...' (repo_id=abc123def456)."
 */
export function extractConflictRepoId(detail?: string | null): string | null {
  if (!detail || typeof detail !== 'string') {
    return null;
  }
  const match = detail.match(/\brepo_id\s*=\s*([A-Za-z0-9_-]+)/i);
  return match?.[1] ? match[1] : null;
}

export function isConflictApiError(err: unknown): err is ApiError {
  return err instanceof ApiError && err.statusCode === 409;
}

export function isNotFoundApiError(err: unknown): err is ApiError {
  return err instanceof ApiError && err.statusCode === 404;
}

export function readPersistedIngestionJob(): PersistedIngestionJob | null {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) {
      return null;
    }
    const raw = window.sessionStorage.getItem(ACTIVE_INGEST_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as Partial<PersistedIngestionJob>;
    if (
      typeof parsed?.repo_id === 'string' &&
      parsed.repo_id.trim() &&
      typeof parsed?.repo_url === 'string' &&
      parsed.repo_url.trim()
    ) {
      return {
        repo_id: parsed.repo_id.trim(),
        repo_url: parsed.repo_url.trim(),
      };
    }
    window.sessionStorage.removeItem(ACTIVE_INGEST_STORAGE_KEY);
    return null;
  } catch {
    return null;
  }
}

export function savePersistedIngestionJob(job: PersistedIngestionJob): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) {
      return;
    }
    const repoId = job.repo_id.trim();
    const repoUrl = job.repo_url.trim();
    if (!repoId || !repoUrl) {
      return;
    }
    window.sessionStorage.setItem(
      ACTIVE_INGEST_STORAGE_KEY,
      JSON.stringify({ repo_id: repoId, repo_url: repoUrl })
    );
  } catch {
    // Safe fallback when sessionStorage is unavailable
  }
}

export function clearPersistedIngestionJob(): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) {
      return;
    }
    window.sessionStorage.removeItem(ACTIVE_INGEST_STORAGE_KEY);
  } catch {
    // Safe fallback when sessionStorage is unavailable
  }
}

function buildTrackingStatusSeed(
  repoId: string,
  repoUrl: string,
  initialStatus: 'queued' | 'running'
): IngestionStatusResponse {
  return {
    repo_id: repoId,
    repo_url: repoUrl,
    current_stage: 'queued',
    status: initialStatus,
    progress_percentage: 0,
    processed_files: 0,
    total_files: 0,
    processed_chunks: 0,
    total_chunks: 0,
    indexed_chunks: 0,
  };
}

const PROGRESS_STAGES: { key: IngestionStage; label: string }[] = [
  { key: 'queued', label: 'Queued' },
  { key: 'cloning', label: 'Cloning' },
  { key: 'scanning', label: 'Scanning' },
  { key: 'parsing', label: 'Parsing' },
  { key: 'embedding', label: 'Embedding' },
  { key: 'indexing', label: 'Indexing' },
  { key: 'completed', label: 'Completed' },
];

interface AnalyzerViewProps {
  activeRepo: IngestionSummary | null;
  onIngestSuccess: (summary: IngestionSummary) => void;
}

export const AnalyzerView: React.FC<AnalyzerViewProps> = ({
  activeRepo,
  onIngestSuccess,
}) => {
  const [repoUrl, setRepoUrl] = useState(activeRepo ? activeRepo.repo_url : '');
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<IngestionStatusResponse | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const isMountedRef = useRef(true);
  const isPollingInFlightRef = useRef(false);
  const activeJobRepoIdRef = useRef<string | null>(null);
  const activeRepoRef = useRef<IngestionSummary | null>(activeRepo);
  const onIngestSuccessRef = useRef(onIngestSuccess);
  const completedHandledRepoIdsRef = useRef<Set<string>>(new Set());

  activeRepoRef.current = activeRepo;
  onIngestSuccessRef.current = onIngestSuccess;

  const stopPolling = () => {
    activeJobRepoIdRef.current = null;
    isPollingInFlightRef.current = false;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const triggerIngestSuccessOnce = (summary: IngestionSummary) => {
    if (!summary.repo_id || completedHandledRepoIdsRef.current.has(summary.repo_id)) {
      return;
    }
    completedHandledRepoIdsRef.current.add(summary.repo_id);
    onIngestSuccessRef.current(summary);
  };

  const scheduleNextPoll = (repoId: string) => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    isPollingInFlightRef.current = true;
    pollTimerRef.current = window.setTimeout(() => {
      pollTimerRef.current = null;
      isPollingInFlightRef.current = false;
      void pollStatus(repoId);
    }, POLL_INTERVAL_MS);
  };

  const applyStatusResponse = (
    status: IngestionStatusResponse,
    options: { fromMountRestore?: boolean; fallbackRepoUrl?: string } = {}
  ) => {
    const resolvedUrl = status.repo_url || options.fallbackRepoUrl || '';

    if (status.status === 'completed') {
      clearPersistedIngestionJob();
      stopPolling();
      setIsLoading(false);
      setInfoMessage(null);
      setConflictMessage(null);
      setJobStatus(status);
      if (resolvedUrl && (!activeRepoRef.current || activeRepoRef.current.repo_id === status.repo_id)) {
        setRepoUrl(resolvedUrl);
      }
      if (status.summary && status.summary.indexing_status === 'completed') {
        setErrorMessage(null);
        triggerIngestSuccessOnce(status.summary);
      } else if (status.summary?.indexing_error) {
        setErrorMessage(status.summary.indexing_error);
      }
      return;
    }

    if (status.status === 'failed') {
      clearPersistedIngestionJob();
      stopPolling();
      setIsLoading(false);
      setInfoMessage(null);
      setConflictMessage(null);
      setJobStatus(status);
      if (resolvedUrl && !activeRepoRef.current) {
        setRepoUrl(resolvedUrl);
      }
      setErrorMessage(
        status.error_message || 'Repository ingestion or indexing failed.'
      );
      return;
    }

    // Active state: queued or running
    setJobStatus(status);
    setIsLoading(true);
    setErrorMessage(null);
    setConflictMessage(null);
    if (resolvedUrl) {
      savePersistedIngestionJob({ repo_id: status.repo_id, repo_url: resolvedUrl });
      if (options.fromMountRestore) {
        setRepoUrl(resolvedUrl);
        setInfoMessage(
          `Resumed live tracking for active ingestion job (repo_id=${status.repo_id}).`
        );
      }
    }
    scheduleNextPoll(status.repo_id);
  };

  const handleStatusFetchError = (err: unknown, savedRepoId?: string) => {
    if (isNotFoundApiError(err)) {
      clearPersistedIngestionJob();
    }
    stopPolling();
    setIsLoading(false);
    setInfoMessage(null);
    setConflictMessage(null);
    if (savedRepoId && isNotFoundApiError(err)) {
      setErrorMessage(
        `Saved ingestion job (${savedRepoId}) was no longer found on the server.`
      );
      return;
    }
    setErrorMessage(
      err instanceof ApiError
        ? err.message
        : (err as Error)?.message ||
          (savedRepoId
            ? 'Failed to restore previous ingestion progress.'
            : 'Failed to retrieve ingestion progress.')
    );
  };

  const pollStatus = async (repoId: string): Promise<void> => {
    if (!isMountedRef.current || activeJobRepoIdRef.current !== repoId || isPollingInFlightRef.current) {
      return;
    }
    isPollingInFlightRef.current = true;

    try {
      const status = await apiClient.getIngestionStatus(repoId);
      if (!isMountedRef.current || activeJobRepoIdRef.current !== repoId) return;

      applyStatusResponse(status);
    } catch (err: any) {
      if (!isMountedRef.current || activeJobRepoIdRef.current !== repoId) return;
      handleStatusFetchError(err);
    } finally {
      if (activeJobRepoIdRef.current !== repoId) {
        isPollingInFlightRef.current = false;
      }
    }
  };

  useEffect(() => {
    let effectCancelled = false;
    isMountedRef.current = true;

    const saved = readPersistedIngestionJob();
    if (saved && activeJobRepoIdRef.current === null) {
      activeJobRepoIdRef.current = saved.repo_id;

      void apiClient
        .getIngestionStatus(saved.repo_id)
        .then((status) => {
          if (
            effectCancelled ||
            !isMountedRef.current ||
            activeJobRepoIdRef.current !== saved.repo_id
          ) {
            return;
          }
          applyStatusResponse(status, {
            fromMountRestore: true,
            fallbackRepoUrl: saved.repo_url,
          });
        })
        .catch((err: any) => {
          if (
            effectCancelled ||
            !isMountedRef.current ||
            activeJobRepoIdRef.current !== saved.repo_id
          ) {
            return;
          }
          handleStatusFetchError(err, saved.repo_id);
        });
    }

    return () => {
      effectCancelled = true;
      isMountedRef.current = false;
      stopPolling();
    };
  }, []);

  useEffect(() => {
    if (activeRepo?.repo_url && !isLoading && !activeJobRepoIdRef.current) {
      setRepoUrl(activeRepo.repo_url);
    }
  }, [activeRepo?.repo_id, activeRepo?.repo_url]);

  const validateUrl = (url: string): boolean => {
    const trimmed = url.trim();
    if (!trimmed) {
      setValidationError('Repository URL cannot be empty.');
      return false;
    }
    const regex = /^https:\/\/github\.com\/[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+(\.git)?\/?$/;
    if (!regex.test(trimmed)) {
      setValidationError(
        'Must be a valid GitHub HTTPS URL (e.g. https://github.com/Khushisengar55/codebase-rag.git)'
      );
      return false;
    }
    setValidationError(null);
    return true;
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setRepoUrl(e.target.value);
    if (validationError) {
      validateUrl(e.target.value);
    }
  };

  const startIngestion = async () => {
    if (!validateUrl(repoUrl) || isLoading) return;

    stopPolling();
    setIsLoading(true);
    setErrorMessage(null);
    setInfoMessage(null);
    setConflictMessage(null);
    setJobStatus(null);

    const trimmedUrl = repoUrl.trim();

    try {
      const scheduled = await apiClient.ingestRepository(trimmedUrl);
      if (!isMountedRef.current) return;

      completedHandledRepoIdsRef.current.delete(scheduled.repo_id);

      // Backward compatibility if backend returns already completed synchronously
      if (scheduled.status === 'completed' && scheduled.indexing_status === 'completed') {
        clearPersistedIngestionJob();
        setIsLoading(false);
        triggerIngestSuccessOnce(scheduled);
        return;
      }

      activeJobRepoIdRef.current = scheduled.repo_id;
      savePersistedIngestionJob({
        repo_id: scheduled.repo_id,
        repo_url: scheduled.repo_url || trimmedUrl,
      });
      setJobStatus(buildTrackingStatusSeed(scheduled.repo_id, scheduled.repo_url || trimmedUrl, 'queued'));

      await pollStatus(scheduled.repo_id);
    } catch (err: any) {
      if (!isMountedRef.current) return;

      if (isConflictApiError(err)) {
        const existingRepoId = extractConflictRepoId(err.detail || err.message);
        if (existingRepoId) {
          activeJobRepoIdRef.current = existingRepoId;
          savePersistedIngestionJob({
            repo_id: existingRepoId,
            repo_url: trimmedUrl,
          });
          setErrorMessage(null);
          setConflictMessage(null);
          setInfoMessage(
            `Ingestion is already running for this repository. Resumed live tracking (repo_id=${existingRepoId}) without starting a duplicate run.`
          );
          setJobStatus(buildTrackingStatusSeed(existingRepoId, trimmedUrl, 'running'));
          await pollStatus(existingRepoId);
          return;
        }

        stopPolling();
        setIsLoading(false);
        setErrorMessage(null);
        setInfoMessage(null);
        setConflictMessage(
          err.message || 'An ingestion job is already in progress for this repository.'
        );
        return;
      }

      stopPolling();
      setIsLoading(false);
      setInfoMessage(null);
      setConflictMessage(null);
      if (err instanceof ApiError) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage(err?.message || 'An unexpected error occurred during ingestion.');
      }
    }
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    await startIngestion();
  };

  const isFailed = jobStatus?.status === 'failed' || Boolean(errorMessage);
  const currentStageIndex = PROGRESS_STAGES.findIndex(
    (s) => s.key === (jobStatus?.current_stage || 'queued')
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Intelligent Ingestion Input Card */}
      <div className="glass-card">
        <div className="section-header">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
              <span className="status-badge violet">Intelligent Ingestion Pipeline</span>
            </div>
            <div className="card-title">
              <GitBranch size={18} color="var(--accent-cyan)" />
              Clone & Index GitHub Repository
            </div>
            <div className="card-desc">
              Shallow git clone (depth 1), AST symbol & notebook parsing, local all-MiniLM-L6-v2 embeddings (384-dim), and ChromaDB persistence.
            </div>
          </div>
        </div>

        <form onSubmit={handleAnalyze} style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <div className="form-group">
            <label className="input-label" htmlFor="repo-url-input">
              GitHub Repository HTTPS URL
            </label>
            <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
              <input
                id="repo-url-input"
                type="text"
                className={`input-field ${validationError ? 'error' : ''}`}
                style={{ flex: 1, minWidth: '240px' }}
                placeholder="https://github.com/username/repository.git"
                value={repoUrl}
                onChange={handleInputChange}
                disabled={isLoading}
              />
              <button
                type="submit"
                className="btn btn-primary"
                disabled={isLoading || !repoUrl.trim()}
              >
                {isLoading ? (
                  <>
                    <Loader2 size={16} className="animate-spin" />
                    Processing Pipeline...
                  </>
                ) : (
                  <>
                    <Search size={16} />
                    Analyze Repository
                  </>
                )}
              </button>
            </div>
            {validationError && <span className="form-error">{validationError}</span>}
            <span className="form-hint">
              HTTPS public repositories only. Existing ChromaDB collections and isolated repo namespaces are preserved.
            </span>
          </div>
        </form>

        {/* Connected Pipeline Stepper & Progress */}
        {(isLoading || jobStatus) && (
          <div
            className="sub-panel"
            style={{
              marginTop: '20px',
              display: 'flex',
              flexDirection: 'column',
              gap: '16px',
              borderColor:
                jobStatus?.status === 'completed'
                  ? 'rgba(16, 185, 129, 0.35)'
                  : isFailed
                  ? 'rgba(244, 63, 94, 0.35)'
                  : 'var(--border-violet)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                {jobStatus?.status === 'completed' ? (
                  <CheckCircle2 size={20} color="var(--accent-emerald)" />
                ) : isFailed ? (
                  <XCircle size={20} color="var(--accent-rose)" />
                ) : (
                  <Loader2 size={20} color="var(--accent-violet)" className="animate-spin" />
                )}
                <div>
                  <div style={{ fontSize: '0.9rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    {jobStatus?.status === 'completed'
                      ? 'Repository Ingestion & Indexing Complete'
                      : isFailed
                      ? 'Pipeline Interrupted'
                      : `Active Stage: ${(jobStatus?.current_stage || 'queued').toUpperCase()}`}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                    Repository ID:{' '}
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>
                      {jobStatus?.repo_id || 'Pending'}
                    </span>
                  </div>
                </div>
              </div>
              <div
                style={{
                  fontSize: '1.125rem',
                  fontWeight: 700,
                  color:
                    jobStatus?.status === 'completed'
                      ? 'var(--accent-emerald)'
                      : isFailed
                      ? 'var(--accent-rose)'
                      : 'var(--accent-cyan)',
                  fontFamily: 'var(--font-mono)',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                {Math.round(jobStatus?.progress_percentage ?? 0)}%
              </div>
            </div>

            {/* Smooth Progress Track */}
            <div className="pipeline-progress-track">
              <div
                className="pipeline-progress-fill"
                style={{
                  width: `${Math.min(100, Math.max(0, jobStatus?.progress_percentage ?? 0))}%`,
                  background:
                    jobStatus?.status === 'completed'
                      ? 'var(--accent-emerald)'
                      : isFailed
                      ? 'var(--accent-rose)'
                      : 'linear-gradient(90deg, var(--accent-violet), var(--accent-cyan))',
                }}
              />
            </div>

            {/* Connected 7-Stage Stepper */}
            <div className="pipeline-stepper">
              {PROGRESS_STAGES.map((st, idx) => {
                const isDone =
                  jobStatus?.status === 'completed' ||
                  (currentStageIndex >= 0 && idx < currentStageIndex);
                const isCurrent =
                  jobStatus?.status !== 'completed' && st.key === jobStatus?.current_stage;
                const stepClass = isCurrent
                  ? isFailed
                    ? 'failed'
                    : 'active'
                  : isDone
                  ? 'done'
                  : '';

                return (
                  <div key={st.key} className={`pipeline-step ${stepClass}`}>
                    <div className="pipeline-step-dot">
                      {isDone ? (
                        <Check size={13} />
                      ) : isCurrent && isFailed ? (
                        <XCircle size={13} />
                      ) : isCurrent ? (
                        <Loader2 size={13} className="animate-spin" />
                      ) : (
                        idx + 1
                      )}
                    </div>
                    <div className="pipeline-step-label">{st.label}</div>
                  </div>
                );
              })}
            </div>

            {/* Real-Time Counts Grid */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
                gap: '10px',
              }}
            >
              <div className="kpi-tile" style={{ background: 'var(--bg-card)' }}>
                <div className="metric-label" style={{ fontSize: '0.68rem' }}>Files Processed</div>
                <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                  {jobStatus?.processed_files ?? 0} / {jobStatus?.total_files ?? 0}
                </div>
              </div>
              <div className="kpi-tile" style={{ background: 'var(--bg-card)' }}>
                <div className="metric-label" style={{ fontSize: '0.68rem' }}>Chunks Embedded</div>
                <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                  {jobStatus?.processed_chunks ?? 0} / {jobStatus?.total_chunks ?? 0}
                </div>
              </div>
              <div className="kpi-tile" style={{ background: 'var(--bg-card)' }}>
                <div className="metric-label" style={{ fontSize: '0.68rem' }}>Indexed in ChromaDB</div>
                <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-cyan)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                  {jobStatus?.indexed_chunks ?? 0}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Informational State for Auto-Attached / Restored Ingestion */}
        {infoMessage && (
          <div className="alert-banner info" style={{ marginTop: '18px' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: '10px', flex: 1 }}>
              <Info size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>
                <div style={{ fontWeight: 600 }}>Ingestion Already In Progress</div>
                <div style={{ color: 'var(--text-primary)', marginTop: '2px', fontSize: '0.78rem' }}>
                  {infoMessage}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Conflict Notice When repo_id Cannot Be Parsed */}
        {conflictMessage && (
          <div className="alert-banner warning" style={{ marginTop: '18px' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: '10px', flex: 1 }}>
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>
                <div style={{ fontWeight: 600 }}>Ingestion Already In Progress</div>
                <div style={{ color: 'var(--text-primary)', marginTop: '2px', fontSize: '0.78rem' }}>
                  {conflictMessage}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Error Feedback & Retry */}
        {errorMessage && (
          <div className="alert-banner error" style={{ marginTop: '18px' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: '10px', flex: 1 }}>
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>
                <div style={{ fontWeight: 600 }}>Repository Ingestion Failed</div>
                <div style={{ color: 'var(--text-primary)', marginTop: '2px', fontSize: '0.78rem' }}>
                  {errorMessage}
                </div>
              </div>
            </div>
            {!isLoading && repoUrl.trim() && (
              <button
                type="button"
                onClick={() => void startIngestion()}
                className="btn btn-secondary"
                style={{ padding: '6px 12px', fontSize: '0.8125rem', flexShrink: 0 }}
              >
                <RefreshCw size={14} />
                Retry
              </button>
            )}
          </div>
        )}
      </div>

      {/* Indexing Results Card */}
      {activeRepo && (
        <div className="glass-card">
          <div className="section-header">
            <div>
              <div className="card-title">
                <CheckCircle2 size={18} color="var(--accent-emerald)" />
                Ingestion & Indexing Summary
              </div>
              <div className="card-desc" style={{ fontFamily: 'var(--font-mono)' }}>
                {activeRepo.repo_url}
              </div>
            </div>
            <span
              className={`status-badge ${
                activeRepo.indexing_status === 'completed'
                  ? 'success'
                  : activeRepo.indexing_status === 'failed'
                  ? 'danger'
                  : 'warning'
              }`}
            >
              <span className="status-dot"></span>
              Indexing: {activeRepo.indexing_status}
            </span>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
              gap: '14px',
            }}
          >
            <div className="kpi-tile">
              <div className="metric-label">Files Processed</div>
              <div className="metric-value" style={{ fontSize: '1.5rem', marginTop: '4px' }}>
                {activeRepo.files_processed}
              </div>
              <div className="metric-meta">{activeRepo.total_files_discovered} total scanned</div>
            </div>

            <div className="kpi-tile">
              <div className="metric-label">Chunks Indexed</div>
              <div className="metric-value" style={{ fontSize: '1.5rem', color: 'var(--accent-cyan)', marginTop: '4px' }}>
                {activeRepo.indexed_chunks}
              </div>
              <div className="metric-meta">{activeRepo.total_chunks} total generated</div>
            </div>

            <div className="kpi-tile">
              <div className="metric-label">Ignored / Filtered</div>
              <div className="metric-value" style={{ fontSize: '1.5rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                {activeRepo.ignored_files}
              </div>
              <div className="metric-meta">Binaries, lockfiles, noisy XML/CSV</div>
            </div>

            <div className="kpi-tile">
              <div className="metric-label">Isolated Repo ID</div>
              <div
                style={{
                  fontSize: '1rem',
                  fontWeight: 700,
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--accent-violet)',
                  marginTop: '10px',
                }}
              >
                {activeRepo.repo_id}
              </div>
            </div>
          </div>

          {activeRepo.indexing_error && (
            <div className="alert-banner warning" style={{ marginTop: '16px' }}>
              <span>
                <strong>Indexing Warning:</strong> {activeRepo.indexing_error}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
