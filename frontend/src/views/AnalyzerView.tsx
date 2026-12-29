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
  FolderOpen,
  Upload,
  X,
} from 'lucide-react';
import {
  IngestionSourceMode,
  IngestionStage,
  IngestionStatusResponse,
  IngestionSummary,
  LocalUploadFileItem,
  UploadSessionResponse,
} from '../types';
import { apiClient, ApiError, createAbortError, isAbortError } from '../api/client';
import {
  ACTIVE_INGEST_STORAGE_KEY,
  clearStoredActiveIngestion,
} from '../context/AuthContext';

export { ACTIVE_INGEST_STORAGE_KEY };
const POLL_INTERVAL_MS = 1500;

export interface PersistedIngestionJob {
  repo_id: string;
  repo_url: string;
  user_id?: string;
}

export interface DeletedProjectNotice {
  repoId: string;
  repoUrl?: string;
  wasActiveRepo: boolean;
  seq: number;
}

export function shouldResetAnalyzerOnProjectDelete(params: {
  deleted: DeletedProjectNotice | null | undefined;
  activeJobRepoId: string | null;
  jobStatusRepoId: string | null;
  currentRepoUrl: string;
}): boolean {
  const { deleted, activeJobRepoId, jobStatusRepoId, currentRepoUrl } = params;
  if (!deleted || !deleted.repoId) {
    return false;
  }
  if (activeJobRepoId) {
    return activeJobRepoId === deleted.repoId;
  }
  if (jobStatusRepoId) {
    return jobStatusRepoId === deleted.repoId;
  }
  if (deleted.wasActiveRepo) {
    return true;
  }
  const cleanDeletedUrl = deleted.repoUrl?.trim() || '';
  return Boolean(cleanDeletedUrl && currentRepoUrl.trim() === cleanDeletedUrl);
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

export function readPersistedIngestionJob(expectedUserId?: string | null): PersistedIngestionJob | null {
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
      const storedUserId = typeof parsed.user_id === 'string' ? parsed.user_id.trim() : '';
      if (expectedUserId !== undefined) {
        const cleanExpected = expectedUserId?.trim() || '';
        if (!cleanExpected || !storedUserId || storedUserId !== cleanExpected) {
          window.sessionStorage.removeItem(ACTIVE_INGEST_STORAGE_KEY);
          return null;
        }
      }
      return {
        repo_id: parsed.repo_id.trim(),
        repo_url: parsed.repo_url.trim(),
        ...(storedUserId ? { user_id: storedUserId } : {}),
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
    const userId = job.user_id?.trim() || '';
    if (!repoId || !repoUrl) {
      return;
    }
    const payload: PersistedIngestionJob = {
      repo_id: repoId,
      repo_url: repoUrl,
      ...(userId ? { user_id: userId } : {}),
    };
    window.sessionStorage.setItem(
      ACTIVE_INGEST_STORAGE_KEY,
      JSON.stringify(payload)
    );
  } catch {
    // Safe fallback when sessionStorage is unavailable
  }
}

export function clearPersistedIngestionJob(): void {
  clearStoredActiveIngestion();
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

const CANCELLING_POLL_INTERVAL_MS = 400;

const LOCAL_UPLOAD_MAX_FILES = 20000;
const LOCAL_UPLOAD_MAX_BYTES = 536_870_912; // 512 MB safe workstation default (configurable server-side up to 2 GB)
const SINGLE_REQUEST_MAX_FILES = 50;
const SINGLE_REQUEST_MAX_BYTES = 10 * 1024 * 1024; // 10 MB fast single-request threshold

export interface BatchUploadProgressState {
  sessionId: string;
  currentBatch: number;
  totalBatches: number;
  uploadedFiles: number;
  totalFiles: number;
  uploadedBytes: number;
  totalBytes: number;
}

export interface ResumableUploadState {
  sessionId: string;
  folderKey: string;
  batches: LocalUploadFileItem[][];
  nextBatchIndex: number;
  uploadedFiles: number;
  uploadedBytes: number;
  totalFiles: number;
  totalBytes: number;
}

/**
 * Reconcile a newly scheduled ingestion response with late user cancellation,
 * persisting/polling only when the request has not been cancelled.
 */
export async function handleScheduledIngestionOutcome(params: {
  scheduled: IngestionSummary;
  fallbackRepoUrl: string;
  isCancelled: () => boolean;
  cancelIngestion: (repoId: string) => Promise<unknown>;
  onTrackJob: (repoId: string, repoUrl: string) => void;
  onSyncCompleted: (summary: IngestionSummary) => void;
  onStartPolling: (repoId: string) => Promise<void>;
}): Promise<'cancelled' | 'completed' | 'polling'> {
  if (params.isCancelled()) {
    if (params.scheduled?.repo_id) {
      await Promise.resolve(params.cancelIngestion(params.scheduled.repo_id)).catch(() => { });
    }
    return 'cancelled';
  }

  if (params.scheduled.status === 'completed' && params.scheduled.indexing_status === 'completed') {
    clearPersistedIngestionJob();
    params.onSyncCompleted(params.scheduled);
    return 'completed';
  }

  const resolvedUrl = params.scheduled.repo_url || params.fallbackRepoUrl;
  params.onTrackJob(params.scheduled.repo_id, resolvedUrl);

  if (params.isCancelled()) {
    clearPersistedIngestionJob();
    if (params.scheduled?.repo_id) {
      await Promise.resolve(params.cancelIngestion(params.scheduled.repo_id)).catch(() => { });
    }
    return 'cancelled';
  }

  await params.onStartPolling(params.scheduled.repo_id);
  return 'polling';
}

export interface LocalFolderUploadExecutionParams {
  folderName: string;
  items: LocalUploadFileItem[];
  totalBytes: number;
  existingResumeState: ResumableUploadState | null;
  signal: AbortSignal;
  isCancelled: () => boolean;
  ingestLocalFolder: (
    items: LocalUploadFileItem[],
    folderName: string,
    signal?: AbortSignal
  ) => Promise<IngestionSummary>;
  createUploadSession: (
    payload: { folder_name?: string; total_files: number; total_bytes: number },
    signal?: AbortSignal
  ) => Promise<UploadSessionResponse>;
  uploadBatchWithRetry: (
    sessionId: string,
    batchIndex: number,
    batchItems: LocalUploadFileItem[],
    signal: AbortSignal
  ) => Promise<unknown>;
  finalizeUploadSession: (sessionId: string, signal?: AbortSignal) => Promise<IngestionSummary>;
  cancelUploadSession: (sessionId: string) => Promise<unknown>;
  cancelIngestion: (repoId: string) => Promise<unknown>;
  onResumeStateChange: (state: ResumableUploadState | null) => void;
  onHasResumableChange: (hasResumable: boolean) => void;
  onBatchProgress: (progress: BatchUploadProgressState | null) => void;
  onUploadingDone: () => void;
  onTrackJob: (repoId: string, repoUrl: string) => void;
  onSyncCompleted: (summary: IngestionSummary) => void;
  onStartPolling: (repoId: string) => Promise<void>;
}

/**
 * Execute either single-request or resumable batched local folder upload with
 * strict post-await cancellation checks at every async boundary.
 */
export async function executeLocalFolderUpload(
  params: LocalFolderUploadExecutionParams
): Promise<'cancelled' | 'completed' | 'polling'> {
  const folderKey = `${params.folderName}:${params.items.length}:${params.totalBytes}`;
  const resumeState =
    params.existingResumeState && params.existingResumeState.folderKey === folderKey
      ? params.existingResumeState
      : null;

  const useSingleRequest =
    !resumeState &&
    params.items.length <= SINGLE_REQUEST_MAX_FILES &&
    params.totalBytes <= SINGLE_REQUEST_MAX_BYTES;

  const checkCancelled = () => params.signal.aborted || params.isCancelled();
  let scheduled: IngestionSummary;

  if (useSingleRequest) {
    params.onBatchProgress(null);
    scheduled = await params.ingestLocalFolder(params.items, params.folderName, params.signal);
    if (checkCancelled()) {
      if (scheduled?.repo_id) {
        await Promise.resolve(params.cancelIngestion(scheduled.repo_id)).catch(() => { });
      }
      return 'cancelled';
    }
  } else {
    let activeResume = resumeState;
    if (!activeResume) {
      const session = await params.createUploadSession(
        {
          folder_name: params.folderName,
          total_files: params.items.length,
          total_bytes: params.totalBytes,
        },
        params.signal
      );
      if (checkCancelled()) {
        if (session?.session_id) {
          await Promise.resolve(params.cancelUploadSession(session.session_id)).catch(() => { });
        }
        return 'cancelled';
      }
      const batches = partitionUploadBatches(
        params.items,
        session.max_batch_files,
        session.max_batch_bytes
      );
      activeResume = {
        sessionId: session.session_id,
        folderKey,
        batches,
        nextBatchIndex: 0,
        uploadedFiles: 0,
        uploadedBytes: 0,
        totalFiles: params.items.length,
        totalBytes: params.totalBytes,
      };
      params.onResumeStateChange(activeResume);
    }

    const totalBatches = activeResume.batches.length;
    for (let idx = activeResume.nextBatchIndex; idx < totalBatches; idx += 1) {
      if (checkCancelled()) {
        await Promise.resolve(params.cancelUploadSession(activeResume.sessionId)).catch(() => { });
        params.onResumeStateChange(null);
        params.onHasResumableChange(false);
        params.onBatchProgress(null);
        return 'cancelled';
      }
      params.onBatchProgress({
        sessionId: activeResume.sessionId,
        currentBatch: idx + 1,
        totalBatches,
        uploadedFiles: activeResume.uploadedFiles,
        totalFiles: activeResume.totalFiles,
        uploadedBytes: activeResume.uploadedBytes,
        totalBytes: activeResume.totalBytes,
      });

      const batchItems = activeResume.batches[idx];
      await params.uploadBatchWithRetry(activeResume.sessionId, idx, batchItems, params.signal);
      if (checkCancelled()) {
        await Promise.resolve(params.cancelUploadSession(activeResume.sessionId)).catch(() => { });
        params.onResumeStateChange(null);
        params.onHasResumableChange(false);
        params.onBatchProgress(null);
        return 'cancelled';
      }

      const batchBytes = batchItems.reduce((sum, item) => sum + (item.file.size || 0), 0);
      activeResume.nextBatchIndex = idx + 1;
      activeResume.uploadedFiles += batchItems.length;
      activeResume.uploadedBytes += batchBytes;
      params.onHasResumableChange(idx + 1 < totalBatches);
      params.onBatchProgress({
        sessionId: activeResume.sessionId,
        currentBatch: idx + 1,
        totalBatches,
        uploadedFiles: activeResume.uploadedFiles,
        totalFiles: activeResume.totalFiles,
        uploadedBytes: activeResume.uploadedBytes,
        totalBytes: activeResume.totalBytes,
      });
    }

    if (checkCancelled()) {
      await Promise.resolve(params.cancelUploadSession(activeResume.sessionId)).catch(() => { });
      params.onResumeStateChange(null);
      params.onHasResumableChange(false);
      params.onBatchProgress(null);
      return 'cancelled';
    }

    scheduled = await params.finalizeUploadSession(activeResume.sessionId, params.signal);
    params.onResumeStateChange(null);
    params.onHasResumableChange(false);
    params.onBatchProgress(null);

    if (checkCancelled()) {
      if (scheduled?.repo_id) {
        await Promise.resolve(params.cancelIngestion(scheduled.repo_id)).catch(() => { });
      }
      return 'cancelled';
    }
  }

  if (checkCancelled()) {
    if (scheduled?.repo_id) {
      await Promise.resolve(params.cancelIngestion(scheduled.repo_id)).catch(() => { });
    }
    return 'cancelled';
  }

  params.onUploadingDone();

  return handleScheduledIngestionOutcome({
    scheduled,
    fallbackRepoUrl: `local://${params.folderName}`,
    isCancelled: checkCancelled,
    cancelIngestion: params.cancelIngestion,
    onTrackJob: params.onTrackJob,
    onSyncCompleted: params.onSyncCompleted,
    onStartPolling: params.onStartPolling,
  });
}

export interface CancelScheduledJobParams {
  repoId: string;
  getCancellingRepoId: () => string | null;
  setCancellingRepoId: (repoId: string | null) => void;
  clearPollTimer: () => void;
  onMarkCancelling: (repoId: string) => void;
  cancelIngestion: (repoId: string) => Promise<unknown>;
  pollStatus: (repoId: string) => Promise<void>;
  onScheduleQuickPoll?: (repoId: string) => void;
  isPollingInFlight?: () => boolean;
}

export async function cancelScheduledIngestionJob({
  repoId,
  getCancellingRepoId,
  setCancellingRepoId,
  clearPollTimer,
  onMarkCancelling,
  cancelIngestion,
  pollStatus,
  onScheduleQuickPoll,
  isPollingInFlight,
}: CancelScheduledJobParams): Promise<boolean> {
  if (!repoId || getCancellingRepoId() === repoId) {
    return false;
  }

  setCancellingRepoId(repoId);
  clearPollTimer();
  onMarkCancelling(repoId);

  try {
    await cancelIngestion(repoId);
  } catch {
    // Ignore 404 (job already reached terminal state) or transient errors;
    // the immediate status poll below reconciles authoritative backend state.
  }

  clearPollTimer();
  if (isPollingInFlight?.()) {
    onScheduleQuickPoll?.(repoId);
  } else {
    await pollStatus(repoId);
  }
  return true;
}

export function partitionUploadBatches(
  items: LocalUploadFileItem[],
  maxBatchFiles: number = 100,
  maxBatchBytes: number = 26_214_400
): LocalUploadFileItem[][] {
  if (!items.length) return [];
  const fileCap = Math.max(1, maxBatchFiles);
  const byteCap = Math.max(1024, maxBatchBytes);
  const batches: LocalUploadFileItem[][] = [];
  let current: LocalUploadFileItem[] = [];
  let currentBytes = 0;

  for (const item of items) {
    const fSize = Math.max(0, item.file.size || 0);
    const wouldExceedFiles = current.length >= fileCap;
    const wouldExceedBytes = current.length > 0 && currentBytes + fSize > byteCap;
    if (wouldExceedFiles || wouldExceedBytes) {
      batches.push(current);
      current = [];
      currentBytes = 0;
    }
    current.push(item);
    currentBytes += fSize;
  }

  if (current.length > 0) {
    batches.push(current);
  }
  return batches;
}

const ALLOWED_EXTENSIONS = new Set([
  '.py', '.ipynb',
  '.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs',
  '.html', '.htm', '.css', '.scss', '.sass', '.less',
  '.json', '.yaml', '.yml', '.toml', '.xml', '.csv',
  '.md', '.rst', '.txt',
  '.c', '.h', '.cpp', '.hpp', '.cc', '.cxx',
  '.java', '.kt', '.kts', '.scala',
  '.go', '.rs', '.rb', '.php', '.swift', '.r',
  '.sh', '.bash', '.zsh', '.bat', '.ps1',
  '.sql', '.graphql', '.gql',
  '.dockerfile',
]);

const ALLOWED_FILENAMES = new Set([
  'Dockerfile', 'Makefile', 'CMakeLists.txt', 'Rakefile',
  '.gitignore', '.dockerignore', '.editorconfig',
]);

const IGNORED_DIRS = new Set([
  '.git', 'node_modules', 'venv', '.venv', '__pycache__',
  'dist', 'build', '.tox', '.mypy_cache', '.ruff_cache',
  '.pytest_cache', 'egg-info', '.eggs', '.idea', '.vscode',
  'vendor', 'target', 'out', 'bin', 'obj',
  '.ipynb_checkpoints',
]);

const SENSITIVE_PATTERNS = [
  '.env', '.env.local', '.env.production', '.env.development',
  'id_rsa', 'id_ed25519', 'id_dsa',
  '.pem', '.key', '.p12', '.pfx', '.jks',
  'credentials.json', 'service-account.json',
  '.npmrc', '.pypirc',
];

const IGNORED_FILENAMES = new Set([
  'package-lock.json', 'yarn.lock', 'pnpm-lock.yaml', 'poetry.lock',
  'cargo.lock', 'pipfile.lock', 'composer.lock', 'gemfile.lock', 'bun.lockb',
]);

const ARCHIVE_OR_LINK_EXTENSIONS = new Set([
  '.zip', '.tar', '.gz', '.tgz', '.bz2', '.xz', '.7z', '.rar',
  '.lnk', '.url', '.symlink',
]);

export interface SelectedFolderSummary {
  folderName: string;
  items: LocalUploadFileItem[];
  totalBytes: number;
  skippedCount: number;
  rawFileCount: number;
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function isEligibleClientUploadPath(relPath: string): boolean {
  const parts = relPath.split('/').filter(Boolean);
  if (parts.length === 0) return false;

  for (let i = 0; i < parts.length - 1; i += 1) {
    const lowerDir = parts[i].toLowerCase();
    if (IGNORED_DIRS.has(lowerDir) || lowerDir.endsWith('.egg-info')) {
      return false;
    }
  }

  const filename = parts[parts.length - 1];
  const lowerName = filename.toLowerCase();
  if (IGNORED_FILENAMES.has(lowerName)) return false;

  for (const pat of SENSITIVE_PATTERNS) {
    if (lowerName === pat || lowerName.endsWith(pat)) {
      return false;
    }
  }

  const dotIdx = lowerName.lastIndexOf('.');
  const ext = dotIdx >= 0 ? lowerName.slice(dotIdx) : '';
  if (ext && ARCHIVE_OR_LINK_EXTENSIONS.has(ext)) return false;

  if (ALLOWED_FILENAMES.has(filename)) return true;
  return Boolean(ext && ALLOWED_EXTENSIONS.has(ext));
}

export function prepareSelectedFolderFiles(
  fileList: File[] | FileList
): SelectedFolderSummary {
  const rawFiles = Array.from(fileList || []);
  if (rawFiles.length === 0) {
    return { folderName: '', items: [], totalBytes: 0, skippedCount: 0, rawFileCount: 0 };
  }

  const rawPaths = rawFiles.map((file) => {
    const rel = ((file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name || '')
      .replace(/\\/g, '/')
      .replace(/^\/+/, '');
    return { file, rel };
  });

  const firstSegs = rawPaths
    .map((entry) => (entry.rel.includes('/') ? entry.rel.split('/')[0] : ''))
    .filter(Boolean);
  const commonRoot =
    firstSegs.length === rawPaths.length && new Set(firstSegs).size === 1
      ? firstSegs[0]
      : '';

  const items: LocalUploadFileItem[] = [];
  let totalBytes = 0;
  let skippedCount = 0;

  for (const { file, rel } of rawPaths) {
    if (!rel) {
      skippedCount += 1;
      continue;
    }
    const trimmedRel =
      commonRoot && rel.startsWith(`${commonRoot}/`) ? rel.slice(commonRoot.length + 1) : rel;

    if (!trimmedRel || !isEligibleClientUploadPath(trimmedRel)) {
      skippedCount += 1;
      continue;
    }

    items.push({ file, relativePath: trimmedRel });
    totalBytes += file.size || 0;
  }

  return {
    folderName: commonRoot || 'local-folder',
    items,
    totalBytes,
    skippedCount,
    rawFileCount: rawFiles.length,
  };
}

interface AnalyzerViewProps {
  activeRepo: IngestionSummary | null;
  onIngestSuccess: (summary: IngestionSummary) => void;
  onJobStatusChange?: (status: IngestionStatusResponse | null) => void;
  lastDeletedProject?: DeletedProjectNotice | null;
  currentUserId?: string | null;
}

export const AnalyzerView: React.FC<AnalyzerViewProps> = ({
  activeRepo,
  onIngestSuccess,
  onJobStatusChange,
  lastDeletedProject = null,
  currentUserId = null,
}) => {
  const initialRepoUrl =
    activeRepo?.repo_url && activeRepo.repo_url.startsWith('https://github.com/')
      ? activeRepo.repo_url
      : '';

  const [sourceMode, setSourceMode] = useState<IngestionSourceMode>(
    activeRepo?.repo_url?.startsWith('local://') ? 'local' : 'github'
  );
  const [repoUrl, setRepoUrl] = useState(initialRepoUrl);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [selectedFolder, setSelectedFolder] = useState<SelectedFolderSummary | null>(null);
  const [localValidationError, setLocalValidationError] = useState<string | null>(null);
  const [isUploadingFolder, setIsUploadingFolder] = useState(false);
  const [batchProgress, setBatchProgress] = useState<BatchUploadProgressState | null>(null);
  const [hasResumableUpload, setHasResumableUpload] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isCancellingJob, setIsCancellingJob] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<IngestionStatusResponse | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const isMountedRef = useRef(true);
  const isPollingInFlightRef = useRef(false);
  const activeJobRepoIdRef = useRef<string | null>(null);
  const cancellingJobRepoIdRef = useRef<string | null>(null);
  const activeRepoRef = useRef<IngestionSummary | null>(activeRepo);
  const onIngestSuccessRef = useRef(onIngestSuccess);
  const onJobStatusChangeRef = useRef(onJobStatusChange);
  const prevUserIdRef = useRef<string | null>(currentUserId ?? null);
  const completedHandledRepoIdsRef = useRef<Set<string>>(new Set());
  const uploadCancelRequestedRef = useRef(false);
  const activeAbortControllerRef = useRef<AbortController | null>(null);
  const submissionAttemptRef = useRef(0);
  const uploadResumeRef = useRef<ResumableUploadState | null>(null);

  activeRepoRef.current = activeRepo;
  onIngestSuccessRef.current = onIngestSuccess;
  onJobStatusChangeRef.current = onJobStatusChange;

  useEffect(() => {
    onJobStatusChangeRef.current?.(jobStatus);
  }, [jobStatus]);

  const clearPollTimer = () => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const stopPolling = () => {
    activeJobRepoIdRef.current = null;
    cancellingJobRepoIdRef.current = null;
    isPollingInFlightRef.current = false;
    setIsCancellingJob(false);
    clearPollTimer();
  };

  const triggerIngestSuccessOnce = (summary: IngestionSummary) => {
    if (!summary.repo_id || completedHandledRepoIdsRef.current.has(summary.repo_id)) {
      return;
    }
    completedHandledRepoIdsRef.current.add(summary.repo_id);
    onIngestSuccessRef.current(summary);
  };

  const scheduleNextPoll = (repoId: string, delayMs: number = POLL_INTERVAL_MS) => {
    clearPollTimer();
    pollTimerRef.current = window.setTimeout(() => {
      pollTimerRef.current = null;
      void pollStatus(repoId);
    }, delayMs);
  };

  const applyStatusResponse = (
    status: IngestionStatusResponse,
    options: { fromMountRestore?: boolean; fallbackRepoUrl?: string } = {}
  ) => {
    const resolvedUrl = status.repo_url || options.fallbackRepoUrl || '';
    const isGithubUrl = resolvedUrl.startsWith('https://github.com/');

    if (status.status === 'completed') {
      clearPersistedIngestionJob();
      stopPolling();
      setIsLoading(false);
      setIsUploadingFolder(false);
      setInfoMessage(null);
      setConflictMessage(null);
      setJobStatus(status);
      if (isGithubUrl && (!activeRepoRef.current || activeRepoRef.current.repo_id === status.repo_id)) {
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

    if (status.status === 'failed' || status.current_stage === 'cancelled') {
      clearPersistedIngestionJob();
      stopPolling();
      setIsLoading(false);
      setIsUploadingFolder(false);
      setInfoMessage(null);
      setConflictMessage(null);
      setJobStatus(status);
      if (isGithubUrl && !activeRepoRef.current) {
        setRepoUrl(resolvedUrl);
      }
      setErrorMessage(
        status.error_message ||
          (status.current_stage === 'cancelled'
            ? 'Repository ingestion cancelled by user.'
            : 'Repository ingestion or indexing failed.')
      );
      return;
    }

    // Active state: queued or running
    setJobStatus(status);
    setIsLoading(true);
    setErrorMessage(null);
    setConflictMessage(null);
    if (resolvedUrl) {
      savePersistedIngestionJob({
        repo_id: status.repo_id,
        repo_url: resolvedUrl,
        user_id: currentUserId ?? undefined,
      });
      if (options.fromMountRestore) {
        if (isGithubUrl) {
          setRepoUrl(resolvedUrl);
          setSourceMode('github');
        } else if (resolvedUrl.startsWith('local://')) {
          setSourceMode('local');
        }
        setInfoMessage(
          `Resumed live tracking for active ingestion job (repo_id=${status.repo_id}).`
        );
      }
    }
    const isCancelling =
      status.current_stage === 'cancelling' ||
      cancellingJobRepoIdRef.current === status.repo_id;
    if (isCancelling) {
      cancellingJobRepoIdRef.current = status.repo_id;
      setIsCancellingJob(true);
      setJobStatus({
        ...status,
        current_stage: 'cancelling',
      });
      setInfoMessage('Cancelling ingestion job and rolling back indexed chunks...');
    } else {
      setIsCancellingJob(false);
    }

    if (!isMountedRef.current) {
      return;
    }
    scheduleNextPoll(
      status.repo_id,
      isCancelling ? CANCELLING_POLL_INTERVAL_MS : POLL_INTERVAL_MS
    );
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
    if (
      !isMountedRef.current ||
      activeJobRepoIdRef.current !== repoId ||
      isPollingInFlightRef.current
    ) {
      return;
    }
    isPollingInFlightRef.current = true;

    try {
      const status = await apiClient.getIngestionStatus(repoId);
      if (
        !isMountedRef.current ||
        activeJobRepoIdRef.current !== repoId
      ) {
        return;
      }

      applyStatusResponse(status);
    } catch (err: any) {
      if (
        !isMountedRef.current ||
        uploadCancelRequestedRef.current ||
        activeJobRepoIdRef.current !== repoId
      ) {
        return;
      }
      handleStatusFetchError(err);
    } finally {
      isPollingInFlightRef.current = false;
    }
  };

  useEffect(() => {
    let effectCancelled = false;
    isMountedRef.current = true;

    const saved = readPersistedIngestionJob(currentUserId ?? undefined);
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
      uploadCancelRequestedRef.current = true;
      submissionAttemptRef.current += 1;
      activeAbortControllerRef.current?.abort();
      activeAbortControllerRef.current = null;
      stopPolling();
    };
  }, []);

  useEffect(() => {
    const nextUserId = currentUserId ?? null;
    if (prevUserIdRef.current !== nextUserId) {
      if (prevUserIdRef.current !== null) {
        stopPolling();
        clearPersistedIngestionJob();
        uploadCancelRequestedRef.current = true;
        submissionAttemptRef.current += 1;
        activeAbortControllerRef.current?.abort();
        activeAbortControllerRef.current = null;
        uploadResumeRef.current = null;
        completedHandledRepoIdsRef.current.clear();
        setRepoUrl('');
        setSelectedFolder(null);
        setValidationError(null);
        setLocalValidationError(null);
        setIsUploadingFolder(false);
        setBatchProgress(null);
        setHasResumableUpload(false);
        setIsLoading(false);
        setErrorMessage(null);
        setInfoMessage(null);
        setConflictMessage(null);
        setJobStatus(null);
      }
      prevUserIdRef.current = nextUserId;
    }
  }, [currentUserId]);

  useEffect(() => {
    if (!lastDeletedProject?.repoId) {
      return;
    }
    const shouldClear = shouldResetAnalyzerOnProjectDelete({
      deleted: lastDeletedProject,
      activeJobRepoId: activeJobRepoIdRef.current,
      jobStatusRepoId: jobStatus?.repo_id ?? null,
      currentRepoUrl: repoUrl,
    });
    if (!shouldClear) {
      return;
    }

    if (
      activeJobRepoIdRef.current === lastDeletedProject.repoId ||
      (!activeJobRepoIdRef.current && jobStatus?.repo_id === lastDeletedProject.repoId)
    ) {
      uploadCancelRequestedRef.current = true;
      submissionAttemptRef.current += 1;
      activeAbortControllerRef.current?.abort();
      activeAbortControllerRef.current = null;
    }

    const saved = readPersistedIngestionJob(currentUserId ?? undefined);
    if (saved?.repo_id === lastDeletedProject.repoId) {
      clearPersistedIngestionJob();
    }

    stopPolling();
    completedHandledRepoIdsRef.current.delete(lastDeletedProject.repoId);
    uploadResumeRef.current = null;
    setHasResumableUpload(false);
    setBatchProgress(null);
    setIsUploadingFolder(false);
    setIsLoading(false);
    setErrorMessage(null);
    setInfoMessage(null);
    setConflictMessage(null);
    setValidationError(null);
    setLocalValidationError(null);
    setJobStatus(null);
    setRepoUrl('');

    if (lastDeletedProject.wasActiveRepo || jobStatus?.repo_url?.startsWith('local://')) {
      setSelectedFolder(null);
      if (folderInputRef.current) {
        folderInputRef.current.value = '';
      }
    }
  }, [lastDeletedProject?.seq]);

  useEffect(() => {
    if (!isLoading && !activeJobRepoIdRef.current) {
      if (jobStatus && activeRepo?.repo_id && jobStatus.repo_id !== activeRepo.repo_id) {
        setJobStatus(null);
        setErrorMessage(null);
        setInfoMessage(null);
        setConflictMessage(null);
      }
      if (activeRepo?.repo_url && activeRepo.repo_url.startsWith('https://github.com/')) {
        setRepoUrl(activeRepo.repo_url);
      } else if (activeRepo?.repo_url?.startsWith('local://')) {
        setRepoUrl('');
      }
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

  const handleModeChange = (mode: IngestionSourceMode) => {
    if (isLoading || mode === sourceMode) return;
    setSourceMode(mode);
    setValidationError(null);
    setLocalValidationError(null);
    setErrorMessage(null);
    setConflictMessage(null);
  };

  const resetPendingUploadSession = () => {
    if (uploadResumeRef.current?.sessionId) {
      void apiClient.cancelUploadSession(uploadResumeRef.current.sessionId).catch(() => { });
    }
    uploadResumeRef.current = null;
    setBatchProgress(null);
    setHasResumableUpload(false);
  };

  const handleClearSelectedFolder = () => {
    if (isLoading) return;
    resetPendingUploadSession();
    setSelectedFolder(null);
    setLocalValidationError(null);
    setErrorMessage(null);
    if (folderInputRef.current) {
      folderInputRef.current.value = '';
    }
  };

  const handleFolderSelectionChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) {
      return;
    }

    resetPendingUploadSession();
    const prepared = prepareSelectedFolderFiles(fileList);
    setSelectedFolder(prepared);
    setErrorMessage(null);
    setInfoMessage(null);
    setConflictMessage(null);

    if (prepared.items.length === 0) {
      setLocalValidationError(
        'No supported source code files were found in the selected folder (binaries, archives, node_modules, and .env files are skipped).'
      );
    } else if (prepared.items.length > LOCAL_UPLOAD_MAX_FILES) {
      setLocalValidationError(
        `Selected folder has ${prepared.items.length} eligible files, exceeding the ${LOCAL_UPLOAD_MAX_FILES} file limit.`
      );
    } else if (prepared.totalBytes > LOCAL_UPLOAD_MAX_BYTES) {
      setLocalValidationError(
        `Selected folder size (${formatFileSize(prepared.totalBytes)}) exceeds the ${formatFileSize(LOCAL_UPLOAD_MAX_BYTES)} upload limit.`
      );
    } else {
      setLocalValidationError(null);
    }
  };

  const handleCancelActiveWork = async () => {
    const activeId = activeJobRepoIdRef.current;

    if (activeId && cancellingJobRepoIdRef.current === activeId) {
      return;
    }

    uploadCancelRequestedRef.current = true;
    const controller = activeAbortControllerRef.current;
    activeAbortControllerRef.current = null;
    controller?.abort();

    if (isUploadingFolder && !activeId) {
      resetPendingUploadSession();
      stopPolling();
      clearPersistedIngestionJob();
      setIsUploadingFolder(false);
      setIsLoading(false);
      setInfoMessage(null);
      setConflictMessage(null);
      setErrorMessage('Folder upload cancelled before indexing completed.');
      return;
    }

    if (activeId) {
      await cancelScheduledIngestionJob({
        repoId: activeId,
        getCancellingRepoId: () => cancellingJobRepoIdRef.current,
        setCancellingRepoId: (id) => {
          cancellingJobRepoIdRef.current = id;
        },
        clearPollTimer,
        onMarkCancelling: (id) => {
          setIsCancellingJob(true);
          setConflictMessage(null);
          setErrorMessage(null);
          setInfoMessage('Cancelling ingestion job and rolling back indexed chunks...');
          setJobStatus((prev) =>
            prev && prev.repo_id === id
              ? {
                  ...prev,
                  current_stage: 'cancelling',
                  error_message:
                    prev.error_message || 'Cancellation requested. Stopping background task...',
                }
              : prev
          );
        },
        cancelIngestion: (repoId) => apiClient.cancelIngestion(repoId),
        pollStatus,
        isPollingInFlight: () => isPollingInFlightRef.current,
        onScheduleQuickPoll: (repoId) => scheduleNextPoll(repoId, 150),
      });
      return;
    }

    stopPolling();
    setIsLoading(false);
    setInfoMessage(null);
    setConflictMessage(null);
    setErrorMessage('Repository ingestion cancelled before scheduling completed.');
  };

  const trackScheduledJob = (repoId: string, resolvedUrl: string) => {
    activeJobRepoIdRef.current = repoId;
    savePersistedIngestionJob({
      repo_id: repoId,
      repo_url: resolvedUrl,
      user_id: currentUserId ?? undefined,
    });
    setJobStatus(buildTrackingStatusSeed(repoId, resolvedUrl, 'queued'));
  };

  const startIngestion = async () => {
    if (!validateUrl(repoUrl) || isLoading) return;

    stopPolling();
    activeAbortControllerRef.current?.abort();
    const attemptId = ++submissionAttemptRef.current;
    const controller = new AbortController();
    activeAbortControllerRef.current = controller;
    uploadCancelRequestedRef.current = false;

    const isCancelled = () =>
      uploadCancelRequestedRef.current ||
      controller.signal.aborted ||
      !isMountedRef.current ||
      submissionAttemptRef.current !== attemptId;

    setIsLoading(true);
    setIsUploadingFolder(false);
    setErrorMessage(null);
    setInfoMessage(null);
    setConflictMessage(null);
    setJobStatus(null);

    const trimmedUrl = repoUrl.trim();

    try {
      const scheduled = await apiClient.ingestRepository(trimmedUrl, controller.signal);
      if (activeAbortControllerRef.current === controller) {
        activeAbortControllerRef.current = null;
      }

      if (scheduled.repo_id) {
        completedHandledRepoIdsRef.current.delete(scheduled.repo_id);
      }

      await handleScheduledIngestionOutcome({
        scheduled,
        fallbackRepoUrl: trimmedUrl,
        isCancelled,
        cancelIngestion: (repoId) => apiClient.cancelIngestion(repoId),
        onTrackJob: trackScheduledJob,
        onSyncCompleted: (summary) => {
          setIsLoading(false);
          triggerIngestSuccessOnce(summary);
        },
        onStartPolling: pollStatus,
      });
    } catch (err: any) {
      if (activeAbortControllerRef.current === controller) {
        activeAbortControllerRef.current = null;
      }
      if (!isMountedRef.current || submissionAttemptRef.current !== attemptId) return;

      if (isCancelled() || isAbortError(err)) {
        stopPolling();
        clearPersistedIngestionJob();
        setIsLoading(false);
        setInfoMessage(null);
        setConflictMessage(null);
        return;
      }

      if (isConflictApiError(err)) {
        const existingRepoId = extractConflictRepoId(err.detail || err.message);
        if (existingRepoId && !isCancelled()) {
          activeJobRepoIdRef.current = existingRepoId;
          savePersistedIngestionJob({
            repo_id: existingRepoId,
            repo_url: trimmedUrl,
            user_id: currentUserId ?? undefined,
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

  const uploadBatchWithRetry = async (
    sessionId: string,
    batchIndex: number,
    batchItems: LocalUploadFileItem[],
    signal: AbortSignal
  ) => {
    const maxAttempts = 3;
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      if (signal.aborted || uploadCancelRequestedRef.current || !isMountedRef.current) {
        throw createAbortError('Folder upload cancelled.');
      }
      try {
        return await apiClient.uploadFolderBatch(sessionId, batchIndex, batchItems, signal);
      } catch (err: any) {
        if (signal.aborted || uploadCancelRequestedRef.current || isAbortError(err)) {
          throw isAbortError(err) ? err : createAbortError('Folder upload cancelled.');
        }
        const isClientValidationErr =
          err instanceof ApiError &&
          typeof err.statusCode === 'number' &&
          err.statusCode >= 400 &&
          err.statusCode < 500 &&
          err.statusCode !== 408 &&
          err.statusCode !== 429;
        if (isClientValidationErr || attempt >= maxAttempts) {
          throw err;
        }
        await new Promise<void>((resolve, reject) => {
          if (signal.aborted) {
            reject(createAbortError('Folder upload cancelled.'));
            return;
          }
          const timer = window.setTimeout(() => {
            signal.removeEventListener('abort', onAbort);
            resolve();
          }, 400 * attempt);
          const onAbort = () => {
            window.clearTimeout(timer);
            reject(createAbortError('Folder upload cancelled.'));
          };
          signal.addEventListener('abort', onAbort, { once: true });
        });
      }
    }
    throw new Error('Upload batch failed after retries.');
  };

  const startLocalUpload = async () => {
    if (isLoading || !selectedFolder || selectedFolder.items.length === 0 || localValidationError) {
      return;
    }

    stopPolling();
    activeAbortControllerRef.current?.abort();
    const attemptId = ++submissionAttemptRef.current;
    const controller = new AbortController();
    activeAbortControllerRef.current = controller;
    uploadCancelRequestedRef.current = false;

    const isCancelled = () =>
      uploadCancelRequestedRef.current ||
      controller.signal.aborted ||
      !isMountedRef.current ||
      submissionAttemptRef.current !== attemptId;

    setIsLoading(true);
    setIsUploadingFolder(true);
    setErrorMessage(null);
    setInfoMessage(null);
    setConflictMessage(null);
    setJobStatus(null);

    try {
      await executeLocalFolderUpload({
        folderName: selectedFolder.folderName,
        items: selectedFolder.items,
        totalBytes: selectedFolder.totalBytes,
        existingResumeState: uploadResumeRef.current,
        signal: controller.signal,
        isCancelled,
        ingestLocalFolder: (items, folderName, signal) =>
          apiClient.ingestLocalFolder(items, folderName, signal),
        createUploadSession: (payload, signal) => apiClient.createUploadSession(payload, signal),
        uploadBatchWithRetry,
        finalizeUploadSession: (sessionId, signal) =>
          apiClient.finalizeUploadSession(sessionId, signal),
        cancelUploadSession: (sessionId) => apiClient.cancelUploadSession(sessionId),
        cancelIngestion: (repoId) => apiClient.cancelIngestion(repoId),
        onResumeStateChange: (state) => {
          if (submissionAttemptRef.current === attemptId) {
            uploadResumeRef.current = state;
          }
        },
        onHasResumableChange: (hasResumable) => {
          if (isMountedRef.current && submissionAttemptRef.current === attemptId) {
            setHasResumableUpload(hasResumable);
          }
        },
        onBatchProgress: (progress) => {
          if (isMountedRef.current && submissionAttemptRef.current === attemptId) {
            setBatchProgress(progress);
          }
        },
        onUploadingDone: () => {
          if (isMountedRef.current && submissionAttemptRef.current === attemptId) {
            setIsUploadingFolder(false);
          }
        },
        onTrackJob: (repoId, resolvedLocalUrl) => {
          if (isCancelled()) return;
          completedHandledRepoIdsRef.current.delete(repoId);
          trackScheduledJob(repoId, resolvedLocalUrl);
        },
        onSyncCompleted: (summary) => {
          if (isCancelled()) return;
          if (summary.repo_id) {
            completedHandledRepoIdsRef.current.delete(summary.repo_id);
          }
          setIsLoading(false);
          triggerIngestSuccessOnce(summary);
        },
        onStartPolling: pollStatus,
      });
      if (activeAbortControllerRef.current === controller) {
        activeAbortControllerRef.current = null;
      }
    } catch (err: any) {
      if (activeAbortControllerRef.current === controller) {
        activeAbortControllerRef.current = null;
      }
      if (!isMountedRef.current || submissionAttemptRef.current !== attemptId) return;

      stopPolling();
      setIsUploadingFolder(false);
      setIsLoading(false);
      setInfoMessage(null);
      setConflictMessage(null);

      if (isCancelled() || isAbortError(err)) {
        clearPersistedIngestionJob();
        uploadResumeRef.current = null;
        setHasResumableUpload(false);
        setBatchProgress(null);
        setErrorMessage('Folder upload cancelled before indexing completed.');
        return;
      }

      const canResume = Boolean(uploadResumeRef.current);
      setHasResumableUpload(canResume);
      if (err instanceof ApiError) {
        if (err.statusCode === 404 && uploadResumeRef.current) {
          uploadResumeRef.current = null;
          setHasResumableUpload(false);
          setBatchProgress(null);
        }
        setErrorMessage(
          canResume && err.statusCode !== 404
            ? `${err.message} Completed batches are preserved — click Retry to resume.`
            : err.message
        );
      } else {
        setErrorMessage(err?.message || 'An unexpected error occurred while uploading the folder.');
      }
    }
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (sourceMode === 'local') {
      await startLocalUpload();
    } else {
      await startIngestion();
    }
  };

  const isCancelledStage = jobStatus?.current_stage === 'cancelled';
  const isCancellingStage =
    isCancellingJob || jobStatus?.current_stage === 'cancelling';
  const isFailed = jobStatus?.status === 'failed' || Boolean(errorMessage);
  const isLocalPipeline =
    isUploadingFolder ||
    Boolean(jobStatus?.repo_url?.startsWith('local://')) ||
    (sourceMode === 'local' && Boolean(jobStatus));
  const visibleStages = isLocalPipeline
    ? PROGRESS_STAGES.filter((s) => s.key !== 'cloning')
    : PROGRESS_STAGES;
  const currentStageIndex = visibleStages.findIndex(
    (s) => s.key === (jobStatus?.current_stage || 'queued')
  );
  const canRetry =
    !isLoading &&
    (sourceMode === 'github'
      ? Boolean(repoUrl.trim())
      : Boolean(selectedFolder && selectedFolder.items.length > 0 && !localValidationError));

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
              {sourceMode === 'local' ? (
                <FolderOpen size={18} color="var(--accent-cyan)" />
              ) : (
                <GitBranch size={18} color="var(--accent-cyan)" />
              )}
              {sourceMode === 'local'
                ? 'Upload & Index Local Project Folder'
                : 'Clone & Index GitHub Repository'}
            </div>
            <div className="card-desc">
              {sourceMode === 'local'
                ? 'Browser folder selection preserving relative paths, AST symbol & notebook parsing, local all-MiniLM-L6-v2 embeddings (384-dim), and ChromaDB persistence.'
                : 'Shallow git clone (depth 1), AST symbol & notebook parsing, local all-MiniLM-L6-v2 embeddings (384-dim), and ChromaDB persistence.'}
            </div>
          </div>

          <div className="segmented-control" role="tablist" aria-label="Ingestion source mode">
            <button
              type="button"
              role="tab"
              aria-selected={sourceMode === 'github'}
              className={sourceMode === 'github' ? 'active' : ''}
              onClick={() => handleModeChange('github')}
              disabled={isLoading}
              style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
            >
              <GitBranch size={14} />
              GitHub URL
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={sourceMode === 'local'}
              className={sourceMode === 'local' ? 'active' : ''}
              onClick={() => handleModeChange('local')}
              disabled={isLoading}
              style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
            >
              <FolderOpen size={14} />
              Local Folder
            </button>
          </div>
        </div>

        <form onSubmit={handleAnalyze} className="analyzer-form" style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {sourceMode === 'github' ? (
            <div className="form-group">
              <label className="input-label" htmlFor="repo-url-input">
                GitHub Repository HTTPS URL
              </label>
              <div className="analyzer-url-row">
                <input
                  id="repo-url-input"
                  type="text"
                  className={`input-field analyzer-url-input ${validationError ? 'error' : ''}`}
                  placeholder="https://github.com/username/repository.git"
                  value={repoUrl}
                  onChange={handleInputChange}
                  disabled={isLoading}
                />
                <button
                  type="submit"
                  className="btn btn-primary analyzer-submit-btn"
                  disabled={isLoading || !repoUrl.trim()}
                >
                  {isLoading ? (
                    <>
                      <Loader2 size={16} className="animate-spin" />
                      {isCancellingStage ? 'Cancelling Pipeline...' : 'Processing Pipeline...'}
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
          ) : (
            <div className="form-group">
              <label className="input-label" htmlFor="local-folder-input">
                Select Local Project Folder
              </label>
              <input
                id="local-folder-input"
                type="file"
                multiple
                style={{ display: 'none' }}
                onChange={handleFolderSelectionChange}
                disabled={isLoading}
                ref={(el) => {
                  folderInputRef.current = el;
                  if (el) {
                    el.setAttribute('webkitdirectory', '');
                    el.setAttribute('directory', '');
                  }
                }}
              />

              <div
                className="sub-panel analyzer-folder-panel"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '12px',
                  borderStyle: selectedFolder ? 'solid' : 'dashed',
                  borderColor: localValidationError
                    ? 'var(--border-rose)'
                    : selectedFolder
                      ? 'var(--border-cyan)'
                      : 'var(--border-default)',
                }}
              >
                <div className="analyzer-folder-meta" style={{ display: 'flex', alignItems: 'center', gap: '12px', minWidth: 0, flex: '1 1 260px' }}>
                  <FolderOpen size={20} color="var(--accent-cyan)" style={{ flexShrink: 0 }} />
                  {selectedFolder ? (
                    <div style={{ minWidth: 0, flex: 1, maxWidth: '100%' }}>
                      <div
                        style={{
                          fontWeight: 600,
                          fontSize: '0.875rem',
                          color: 'var(--text-primary)',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {selectedFolder.folderName}
                      </div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                        <strong>{selectedFolder.items.length}</strong> supported files ({formatFileSize(selectedFolder.totalBytes)})
                        {selectedFolder.skippedCount > 0 && (
                          <span style={{ color: 'var(--text-muted)' }}>
                            {' '}• {selectedFolder.skippedCount} ignored (binaries, archives, node_modules, .env)
                          </span>
                        )}
                      </div>
                    </div>
                  ) : (
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div style={{ fontWeight: 600, fontSize: '0.875rem', color: 'var(--text-primary)' }}>
                        No folder selected yet
                      </div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '2px' }}>
                        Choose a folder from your computer. Nested folder paths are preserved for citations and analytics.
                      </div>
                    </div>
                  )}
                </div>

                <div className="analyzer-folder-actions" style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => folderInputRef.current?.click()}
                    disabled={isLoading}
                  >
                    <FolderOpen size={15} />
                    {selectedFolder ? 'Change Folder' : 'Browse Folder'}
                  </button>
                  {selectedFolder && (
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={handleClearSelectedFolder}
                      disabled={isLoading}
                      aria-label="Clear selected folder"
                    >
                      <X size={15} />
                      Clear
                    </button>
                  )}
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={
                      isLoading ||
                      !selectedFolder ||
                      selectedFolder.items.length === 0 ||
                      Boolean(localValidationError)
                    }
                  >
                    {isUploadingFolder ? (
                      <>
                        <Loader2 size={16} className="animate-spin" />
                        Uploading Folder...
                      </>
                    ) : isLoading ? (
                      <>
                        <Loader2 size={16} className="animate-spin" />
                        {isCancellingStage ? 'Cancelling Pipeline...' : 'Processing Pipeline...'}
                      </>
                    ) : (
                      <>
                        <Upload size={16} />
                        {hasResumableUpload ? 'Resume Batch Upload' : 'Upload & Analyze Folder'}
                      </>
                    )}
                  </button>
                </div>
              </div>

              {localValidationError && <span className="form-error">{localValidationError}</span>}
              <span className="form-hint">
                Up to {LOCAL_UPLOAD_MAX_FILES.toLocaleString()} source files ({formatFileSize(LOCAL_UPLOAD_MAX_BYTES)} workstation default; larger folders automatically upload in resumable batches). Sensitive files (.env, keys), lockfiles, binaries, and archives are excluded.
              </span>
            </div>
          )}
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
                  ? 'var(--border-emerald)'
                  : isFailed
                    ? 'var(--border-rose)'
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
                    {isUploadingFolder && batchProgress
                      ? `Uploading Folder Batch ${batchProgress.currentBatch} / ${batchProgress.totalBatches}...`
                      : isUploadingFolder
                        ? 'Uploading & Validating Folder Files...'
                        : jobStatus?.status === 'completed'
                          ? 'Repository Ingestion & Indexing Complete'
                          : isCancelledStage
                            ? 'Repository Ingestion Cancelled'
                            : isFailed
                              ? 'Pipeline Interrupted'
                              : isCancellingStage
                                ? 'Cancelling Ingestion Job...'
                                : `Active Stage: ${(jobStatus?.current_stage || 'queued').toUpperCase()}`}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                    {isUploadingFolder && batchProgress ? (
                      <>
                        {batchProgress.uploadedFiles} / {batchProgress.totalFiles} files (
                        {formatFileSize(batchProgress.uploadedBytes)} /{' '}
                        {formatFileSize(batchProgress.totalBytes)}) • Session{' '}
                        <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>
                          {batchProgress.sessionId}
                        </span>
                      </>
                    ) : (
                      <>
                        Repository ID:{' '}
                        <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>
                          {jobStatus?.repo_id || 'Pending'}
                        </span>
                      </>
                    )}
                  </div>
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                {isLoading && (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                    onClick={() => void handleCancelActiveWork()}
                    disabled={isCancellingStage}
                  >
                    {isCancellingStage ? (
                      <Loader2 size={13} className="animate-spin" />
                    ) : (
                      <X size={13} />
                    )}
                    {isCancellingStage ? 'Cancelling...' : 'Cancel'}
                  </button>
                )}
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
                  {isUploadingFolder && batchProgress
                    ? `${Math.round(
                      (batchProgress.uploadedFiles / Math.max(1, batchProgress.totalFiles)) * 100
                    )}%`
                    : `${Math.round(jobStatus?.progress_percentage ?? 0)}%`}
                </div>
              </div>
            </div>

            {/* Smooth Progress Track */}
            <div className="pipeline-progress-track">
              <div
                className="pipeline-progress-fill"
                style={{
                  width: `${isUploadingFolder && batchProgress
                    ? Math.min(
                      100,
                      Math.round(
                        (batchProgress.uploadedFiles / Math.max(1, batchProgress.totalFiles)) * 100
                      )
                    )
                    : Math.min(100, Math.max(0, jobStatus?.progress_percentage ?? 0))
                    }%`,
                  background:
                    jobStatus?.status === 'completed'
                      ? 'var(--accent-emerald)'
                      : isFailed
                        ? 'var(--accent-rose)'
                        : 'linear-gradient(90deg, var(--accent-violet), var(--accent-cyan))',
                }}
              />
            </div>

            {/* Connected Stage Stepper */}
            <div className="pipeline-stepper">
              {visibleStages.map((st, idx) => {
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
              <div className="kpi-tile" style={{ background: 'var(--bg-glass-strong)', borderTop: '2px solid var(--chart-cyan)' }}>
                <div className="metric-label" style={{ fontSize: '0.68rem' }}>Files Processed</div>
                <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                  {jobStatus?.processed_files ?? 0} / {jobStatus?.total_files ?? 0}
                </div>
              </div>
              <div className="kpi-tile" style={{ background: 'var(--bg-glass-strong)', borderTop: '2px solid var(--chart-violet)' }}>
                <div className="metric-label" style={{ fontSize: '0.68rem' }}>Chunks Embedded</div>
                <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontVariantNumeric: 'tabular-nums' }}>
                  {jobStatus?.processed_chunks ?? 0} / {jobStatus?.total_chunks ?? 0}
                </div>
              </div>
              <div className="kpi-tile" style={{ background: 'var(--bg-glass-strong)', borderTop: '2px solid var(--chart-emerald)' }}>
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
                <div style={{ fontWeight: 600 }}>
                  {isCancellingStage ? 'Cancelling Ingestion Job' : 'Ingestion Already In Progress'}
                </div>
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
                <div style={{ fontWeight: 600 }}>
                  {isCancelledStage || errorMessage.toLowerCase().includes('cancelled')
                    ? 'Repository Ingestion Cancelled'
                    : 'Repository Ingestion Failed'}
                </div>
                <div style={{ color: 'var(--text-primary)', marginTop: '2px', fontSize: '0.78rem' }}>
                  {errorMessage}
                </div>
              </div>
            </div>
            {canRetry && (
              <button
                type="button"
                onClick={() => void (sourceMode === 'local' ? startLocalUpload() : startIngestion())}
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
              className={`status-badge ${activeRepo.indexing_status === 'completed'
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
            <div className="kpi-tile" style={{ borderTop: '3px solid var(--chart-cyan)' }}>
              <div className="metric-label">Files Processed</div>
              <div className="metric-value" style={{ fontSize: '1.5rem', marginTop: '4px' }}>
                {activeRepo.files_processed}
              </div>
              <div className="metric-meta">{activeRepo.total_files_discovered} total scanned</div>
            </div>

            <div className="kpi-tile" style={{ borderTop: '3px solid var(--chart-violet)' }}>
              <div className="metric-label">Chunks Indexed</div>
              <div className="metric-value" style={{ fontSize: '1.5rem', color: 'var(--accent-cyan)', marginTop: '4px' }}>
                {activeRepo.indexed_chunks}
              </div>
              <div className="metric-meta">{activeRepo.total_chunks} total generated</div>
            </div>

            <div className="kpi-tile" style={{ borderTop: '3px solid var(--chart-blue)' }}>
              <div className="metric-label">Ignored / Filtered</div>
              <div className="metric-value" style={{ fontSize: '1.5rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                {activeRepo.ignored_files}
              </div>
              <div className="metric-meta">Binaries, lockfiles, noisy XML/CSV</div>
            </div>

            <div className="kpi-tile" style={{ borderTop: '3px solid var(--chart-emerald)' }}>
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
