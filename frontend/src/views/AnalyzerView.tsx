import React, { useEffect, useRef, useState } from 'react';
import {
  GitBranch,
  Search,
  CheckCircle2,
  AlertCircle,
  Loader2,
} from 'lucide-react';
import { IngestionStage, IngestionStatusResponse, IngestionSummary } from '../types';
import { apiClient, ApiError } from '../api/client';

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
  const [jobStatus, setJobStatus] = useState<IngestionStatusResponse | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const isMountedRef = useRef(true);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      stopPolling();
    };
  }, []);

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

  const pollStatus = async (repoId: string) => {
    try {
      const status = await apiClient.getIngestionStatus(repoId);
      if (!isMountedRef.current) return;

      setJobStatus(status);

      if (status.status === 'completed') {
        stopPolling();
        setIsLoading(false);
        if (status.summary && status.summary.indexing_status === 'completed') {
          onIngestSuccess(status.summary);
        }
      } else if (status.status === 'failed') {
        stopPolling();
        setIsLoading(false);
        setErrorMessage(
          status.error_message || 'Repository ingestion or indexing failed.'
        );
      }
    } catch (err: any) {
      if (!isMountedRef.current) return;
      stopPolling();
      setIsLoading(false);
      setErrorMessage(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to retrieve ingestion progress.'
      );
    }
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!validateUrl(repoUrl) || isLoading) return;

    stopPolling();
    setIsLoading(true);
    setErrorMessage(null);
    setJobStatus(null);

    try {
      const scheduled = await apiClient.ingestRepository(repoUrl);
      if (!isMountedRef.current) return;

      // Backward compatibility if backend returns already completed synchronously
      if (scheduled.status === 'completed' && scheduled.indexing_status === 'completed') {
        setIsLoading(false);
        onIngestSuccess(scheduled);
        return;
      }

      setJobStatus({
        repo_id: scheduled.repo_id,
        repo_url: scheduled.repo_url,
        current_stage: 'queued',
        status: 'queued',
        progress_percentage: 0,
        processed_files: 0,
        total_files: 0,
        processed_chunks: 0,
        total_chunks: 0,
        indexed_chunks: 0,
      });

      await pollStatus(scheduled.repo_id);
      if (isMountedRef.current && pollTimerRef.current === null) {
        pollTimerRef.current = window.setInterval(() => {
          void pollStatus(scheduled.repo_id);
        }, 1500);
      }
    } catch (err: any) {
      if (!isMountedRef.current) return;
      stopPolling();
      setIsLoading(false);
      if (err instanceof ApiError) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage(err?.message || 'An unexpected error occurred during ingestion.');
      }
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Input Card */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <GitBranch size={18} color="var(--accent-cyan)" />
              Clone & Index GitHub Repository
            </div>
            <div className="card-desc">
              Executes shallow clone (depth 1), AST-level symbol parsing, local Sentence Transformers (all-MiniLM-L6-v2) embeddings, and ChromaDB (codebase_rag_local) persistence.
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
                style={{ flex: 1, minWidth: '280px' }}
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
                    Analyzing Pipeline...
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
              Supported schemes: HTTPS only. Unsafe schemes, subpaths, and malicious inputs are automatically rejected.
            </span>
          </div>
        </form>

        {/* Real-Time Ingestion Progress State */}
        {(isLoading || jobStatus) && jobStatus?.status !== 'failed' && (
          <div
            style={{
              marginTop: '20px',
              padding: '16px',
              background: 'var(--bg-tertiary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              display: 'flex',
              flexDirection: 'column',
              gap: '14px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                {jobStatus?.status === 'completed' ? (
                  <CheckCircle2 size={20} color="var(--accent-emerald)" />
                ) : (
                  <Loader2 size={20} color="var(--accent-cyan)" className="animate-spin" />
                )}
                <div>
                  <div style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    {jobStatus?.status === 'completed'
                      ? 'Repository Ingestion & Indexing Complete'
                      : `Stage: ${(jobStatus?.current_stage || 'queued').toUpperCase()}`}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                    Repo ID: <span style={{ fontFamily: 'var(--font-mono)' }}>{jobStatus?.repo_id}</span>
                  </div>
                </div>
              </div>
              <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-cyan)', fontFamily: 'var(--font-mono)' }}>
                {Math.round(jobStatus?.progress_percentage ?? 0)}%
              </div>
            </div>

            {/* Progress Bar */}
            <div
              style={{
                width: '100%',
                height: '8px',
                background: 'var(--bg-secondary)',
                borderRadius: '999px',
                overflow: 'hidden',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div
                style={{
                  width: `${Math.min(100, Math.max(0, jobStatus?.progress_percentage ?? 0))}%`,
                  height: '100%',
                  background: jobStatus?.status === 'completed' ? 'var(--accent-emerald)' : 'var(--accent-cyan)',
                  transition: 'width 0.3s ease',
                }}
              />
            </div>

            {/* Stage Indicators */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
              {PROGRESS_STAGES.map((st, idx) => {
                const currentIdx = PROGRESS_STAGES.findIndex((s) => s.key === (jobStatus?.current_stage || 'queued'));
                const isDone = jobStatus?.status === 'completed' || (currentIdx >= 0 && idx < currentIdx);
                const isCurrent = jobStatus?.status !== 'completed' && st.key === jobStatus?.current_stage;
                return (
                  <span
                    key={st.key}
                    style={{
                      fontSize: '0.7rem',
                      fontWeight: 600,
                      padding: '3px 8px',
                      borderRadius: '999px',
                      background: isCurrent
                        ? 'rgba(34, 211, 238, 0.16)'
                        : isDone
                        ? 'rgba(16, 185, 129, 0.14)'
                        : 'var(--bg-secondary)',
                      color: isCurrent
                        ? 'var(--accent-cyan)'
                        : isDone
                        ? 'var(--accent-emerald)'
                        : 'var(--text-muted)',
                      border: isCurrent
                        ? '1px solid rgba(34, 211, 238, 0.4)'
                        : '1px solid var(--border-subtle)',
                    }}
                  >
                    {st.label}
                  </span>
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
              <div style={{ background: 'var(--bg-secondary)', padding: '10px 12px', borderRadius: '6px' }}>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>FILES</div>
                <div style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px' }}>
                  {jobStatus?.processed_files ?? 0} / {jobStatus?.total_files ?? 0}
                </div>
              </div>
              <div style={{ background: 'var(--bg-secondary)', padding: '10px 12px', borderRadius: '6px' }}>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>CHUNKS PROCESSED</div>
                <div style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px' }}>
                  {jobStatus?.processed_chunks ?? 0} / {jobStatus?.total_chunks ?? 0}
                </div>
              </div>
              <div style={{ background: 'var(--bg-secondary)', padding: '10px 12px', borderRadius: '6px' }}>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>INDEXED IN CHROMADB</div>
                <div style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--accent-cyan)', marginTop: '2px' }}>
                  {jobStatus?.indexed_chunks ?? 0}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Error Feedback */}
        {errorMessage && (
          <div
            style={{
              marginTop: '20px',
              padding: '16px',
              background: 'rgba(244, 63, 94, 0.1)',
              border: '1px solid rgba(244, 63, 94, 0.3)',
              borderRadius: '8px',
              display: 'flex',
              alignItems: 'flex-start',
              gap: '12px',
            }}
          >
            <AlertCircle size={20} color="var(--accent-rose)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <div style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--accent-rose)' }}>
                Repository Ingestion Failed
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-primary)', marginTop: '4px' }}>
                {errorMessage}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Indexing Results Card */}
      {activeRepo && (
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <CheckCircle2 size={18} color="var(--accent-emerald)" />
                Ingestion & Indexing Summary
              </div>
              <div className="card-desc">Repository: {activeRepo.repo_url}</div>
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
              Indexing: {activeRepo.indexing_status}
            </span>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
              gap: '16px',
            }}
          >
            <div style={{ background: 'var(--bg-tertiary)', padding: '16px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>FILES PROCESSED</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '4px' }}>
                {activeRepo.files_processed}
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                {activeRepo.total_files_discovered} total scanned
              </div>
            </div>

            <div style={{ background: 'var(--bg-tertiary)', padding: '16px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>CHUNKS INDEXED</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--accent-cyan)', marginTop: '4px' }}>
                {activeRepo.indexed_chunks}
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                {activeRepo.total_chunks} total generated
              </div>
            </div>

            <div style={{ background: 'var(--bg-tertiary)', padding: '16px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>IGNORED / FILTERED</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--text-secondary)', marginTop: '4px' }}>
                {activeRepo.ignored_files}
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                Binaries, node_modules, .env
              </div>
            </div>

            <div style={{ background: 'var(--bg-tertiary)', padding: '16px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>ISOLATED REPO ID</div>
              <div
                style={{
                  fontSize: '1rem',
                  fontWeight: 600,
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--text-primary)',
                  marginTop: '8px',
                }}
              >
                {activeRepo.repo_id}
              </div>
            </div>
          </div>

          {activeRepo.indexing_error && (
            <div
              style={{
                marginTop: '16px',
                padding: '12px 16px',
                background: 'rgba(244, 63, 94, 0.1)',
                border: '1px solid rgba(244, 63, 94, 0.3)',
                borderRadius: '8px',
                color: 'var(--accent-rose)',
                fontSize: '0.8125rem',
              }}
            >
              <strong>Indexing Warning:</strong> {activeRepo.indexing_error}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
