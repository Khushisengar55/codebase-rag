import {
  ChatMessage,
  ChatSessionMessage,
  IngestionStatusResponse,
  IngestionSummary,
  SavedProject,
} from '../types';

export const SELECTED_PROJECT_STORAGE_KEY = 'codebase-rag-selected-project';

interface PersistedSelectedProject {
  user_id: string;
  repo_id: string;
  updated_at: string;
}

export type WorkspaceNormalizedStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface WorkspaceStatusDescriptor {
  repoUrl: string;
  repoId: string;
  label: string;
  badgeClass:
    | 'badge-success'
    | 'badge-info'
    | 'badge-warning'
    | 'badge-danger'
    | 'badge-neutral';
  normalizedState: WorkspaceNormalizedStatus;
}

function normalizeTextStatus(raw?: string | null): string {
  return (raw || '').trim().toLowerCase();
}

/**
 * Derive a single unified Sidebar workspace status pill from live ingestion state or active repository metadata.
 */
export function deriveSidebarWorkspaceStatus(
  activeRepo: IngestionSummary | null,
  activeIngestionJob?: IngestionStatusResponse | null,
  preferSavedRepo: boolean = false
): WorkspaceStatusDescriptor | null {
  const job = activeIngestionJob ?? null;
  const repo = activeRepo ?? null;

  const jobIsActive = Boolean(
    job && (job.status === 'queued' || job.status === 'running')
  );
  const useJob =
    Boolean(job) &&
    (jobIsActive || !repo || (!preferSavedRepo && Boolean(job)));

  if (useJob && job) {
    const status = normalizeTextStatus(job.status);
    const stage = normalizeTextStatus(job.current_stage);
    const chunksCount =
      job.summary?.indexed_chunks ??
      job.indexed_chunks ??
      (repo && repo.repo_id === job.repo_id ? repo.indexed_chunks : 0);

    if (stage === 'cancelled') {
      return {
        repoUrl: job.repo_url,
        repoId: job.repo_id,
        label: 'Cancelled',
        badgeClass: 'badge-neutral',
        normalizedState: 'cancelled',
      };
    }

    if (status === 'queued') {
      return {
        repoUrl: job.repo_url,
        repoId: job.repo_id,
        label: 'Queued',
        badgeClass: 'badge-warning',
        normalizedState: 'queued',
      };
    }

    if (status === 'running') {
      if (stage === 'cancelling') {
        return {
          repoUrl: job.repo_url,
          repoId: job.repo_id,
          label: 'Cancelling...',
          badgeClass: 'badge-warning',
          normalizedState: 'running',
        };
      }
      const pct = Math.round(Number(job.progress_percentage) || 0);
      return {
        repoUrl: job.repo_url,
        repoId: job.repo_id,
        label: pct > 0 && pct < 100 ? `Running • ${pct}%` : 'Running',
        badgeClass: 'badge-info',
        normalizedState: 'running',
      };
    }

    if (status === 'failed') {
      return {
        repoUrl: job.repo_url,
        repoId: job.repo_id,
        label: 'Failed',
        badgeClass: 'badge-danger',
        normalizedState: 'failed',
      };
    }

    if (status === 'completed') {
      if (job.summary && normalizeTextStatus(job.summary.indexing_status) === 'failed') {
        return {
          repoUrl: job.repo_url,
          repoId: job.repo_id,
          label: 'Failed',
          badgeClass: 'badge-danger',
          normalizedState: 'failed',
        };
      }
      return {
        repoUrl: job.repo_url,
        repoId: job.repo_id,
        label: chunksCount > 0 ? `Completed • ${chunksCount} chunks` : 'Completed',
        badgeClass: 'badge-success',
        normalizedState: 'completed',
      };
    }
  }

  if (!repo) {
    return null;
  }

  const idxStatus = normalizeTextStatus(repo.indexing_status);
  const overallStatus = normalizeTextStatus(repo.status);
  const errText = normalizeTextStatus(repo.error || repo.indexing_error);

  if (idxStatus === 'completed') {
    return {
      repoUrl: repo.repo_url,
      repoId: repo.repo_id,
      label:
        repo.indexed_chunks > 0
          ? `Completed • ${repo.indexed_chunks} chunks`
          : 'Completed',
      badgeClass: 'badge-success',
      normalizedState: 'completed',
    };
  }

  if (overallStatus === 'cancelled' || idxStatus === 'cancelled' || errText.includes('cancelled')) {
    return {
      repoUrl: repo.repo_url,
      repoId: repo.repo_id,
      label: 'Cancelled',
      badgeClass: 'badge-neutral',
      normalizedState: 'cancelled',
    };
  }

  if (idxStatus === 'failed' || overallStatus === 'failed') {
    return {
      repoUrl: repo.repo_url,
      repoId: repo.repo_id,
      label: 'Failed',
      badgeClass: 'badge-danger',
      normalizedState: 'failed',
    };
  }

  if (idxStatus === 'running' || overallStatus === 'running') {
    return {
      repoUrl: repo.repo_url,
      repoId: repo.repo_id,
      label: 'Running',
      badgeClass: 'badge-info',
      normalizedState: 'running',
    };
  }

  return {
    repoUrl: repo.repo_url,
    repoId: repo.repo_id,
    label: 'Queued',
    badgeClass: 'badge-warning',
    normalizedState: 'queued',
  };
}

export function clearStoredSelectedProject(): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return;
    }
    window.localStorage.removeItem(SELECTED_PROJECT_STORAGE_KEY);
  } catch {
    // Safe fallback when storage is unavailable
  }
}

export function clearIncompatibleSelectedProject(expectedUserId?: string | null): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return;
    }
    const raw = window.localStorage.getItem(SELECTED_PROJECT_STORAGE_KEY);
    if (!raw) {
      return;
    }
    const cleanExpected = expectedUserId?.trim() || '';
    if (!cleanExpected) {
      window.localStorage.removeItem(SELECTED_PROJECT_STORAGE_KEY);
      return;
    }
    const parsed = JSON.parse(raw) as Partial<PersistedSelectedProject>;
    const storedUserId = typeof parsed?.user_id === 'string' ? parsed.user_id.trim() : '';
    const storedRepoId = typeof parsed?.repo_id === 'string' ? parsed.repo_id.trim() : '';
    if (!storedUserId || !storedRepoId || storedUserId !== cleanExpected) {
      window.localStorage.removeItem(SELECTED_PROJECT_STORAGE_KEY);
    }
  } catch {
    clearStoredSelectedProject();
  }
}

export function savePersistedSelectedProject(userId: string, repoId: string): void {
  const cleanUser = userId?.trim() || '';
  const cleanRepo = repoId?.trim() || '';
  if (!cleanUser || !cleanRepo) {
    return;
  }
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return;
    }
    const payload: PersistedSelectedProject = {
      user_id: cleanUser,
      repo_id: cleanRepo,
      updated_at: new Date().toISOString(),
    };
    window.localStorage.setItem(SELECTED_PROJECT_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // Safe fallback when storage is unavailable
  }
}

export function readPersistedSelectedProject(expectedUserId?: string | null): string | null {
  const cleanExpected = expectedUserId?.trim() || '';
  if (!cleanExpected) {
    return null;
  }
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return null;
    }
    const raw = window.localStorage.getItem(SELECTED_PROJECT_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as Partial<PersistedSelectedProject>;
    const storedUserId = typeof parsed?.user_id === 'string' ? parsed.user_id.trim() : '';
    const storedRepoId = typeof parsed?.repo_id === 'string' ? parsed.repo_id.trim() : '';
    if (!storedUserId || !storedRepoId || storedUserId !== cleanExpected) {
      window.localStorage.removeItem(SELECTED_PROJECT_STORAGE_KEY);
      return null;
    }
    return storedRepoId;
  } catch {
    clearStoredSelectedProject();
    return null;
  }
}

/**
 * Restore the last explicitly selected project if it still exists in the user's project list;
 * otherwise clear stale selection and fall back to a valid existing project (never a deleted one).
 */
export function resolveRestoredProject(
  projects: SavedProject[],
  preferredRepoId: string | null
): { selected: SavedProject | null; shouldClearStored: boolean } {
  if (!projects || projects.length === 0) {
    return {
      selected: null,
      shouldClearStored: Boolean(preferredRepoId),
    };
  }
  if (preferredRepoId) {
    const matched = projects.find((project) => project.repo_id === preferredRepoId);
    if (matched) {
      return { selected: matched, shouldClearStored: false };
    }
    const fallback =
      projects.find((project) => project.indexing_status === 'completed') || projects[0];
    return { selected: fallback, shouldClearStored: true };
  }
  const fallback =
    projects.find((project) => project.indexing_status === 'completed') || projects[0];
  return { selected: fallback, shouldClearStored: false };
}

/**
 * Convert a PostgreSQL SavedProject record into an active workspace IngestionSummary.
 */
export function savedProjectToIngestionSummary(project: SavedProject): IngestionSummary {
  const status = project.indexing_status || 'pending';
  return {
    repo_id: project.repo_id,
    repo_url: project.repo_url,
    total_files_discovered: project.total_files_discovered ?? 0,
    supported_files: project.supported_files ?? 0,
    ignored_files: project.ignored_files ?? 0,
    files_processed: project.files_processed ?? 0,
    language_counts: project.language_counts || {},
    status,
    ingestion_status: status,
    indexing_status: status,
    total_chunks: project.total_chunks ?? 0,
    indexed_chunks: project.indexed_chunks ?? 0,
    indexing_error: null,
    error: null,
  };
}

/**
 * Convert a persisted backend ChatSessionMessage row into a ChatView ChatMessage.
 */
export function chatSessionMessageToChatMessage(msg: ChatSessionMessage): ChatMessage {
  let formattedTime = msg.created_at;
  try {
    const parsed = new Date(msg.created_at);
    if (!Number.isNaN(parsed.getTime())) {
      formattedTime = parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }
  } catch {
    formattedTime = msg.created_at;
  }

  return {
    id: msg.id,
    role: msg.role,
    content: msg.content,
    timestamp: formattedTime,
    citations: Array.isArray(msg.citations) ? msg.citations : [],
    ...(typeof msg.retrieved_chunks_count === 'number'
      ? { retrievedCount: msg.retrieved_chunks_count }
      : {}),
    ...(typeof msg.distinct_files_count === 'number'
      ? { distinctFilesCount: msg.distinct_files_count }
      : {}),
    ...(msg.evidence_scope ? { evidenceScope: msg.evidence_scope } : {}),
    ...(msg.query_intent ? { queryIntent: msg.query_intent } : {}),
    ...(typeof msg.retrieval_passes === 'number'
      ? { retrievalPasses: msg.retrieval_passes }
      : {}),
    ...(msg.search_mode ? { searchMode: msg.search_mode } : {}),
    isError: Boolean(msg.is_error),
  };
}

/**
 * Derive a clean human-readable label for a saved project.
 */
export function formatSavedProjectLabel(
  project: Pick<SavedProject, 'display_name' | 'repo_url' | 'repo_id'>
): string {
  const display = (project.display_name || '').trim();
  if (display) {
    return display.replace(/^https:\/\/github\.com\//i, '').replace(/\.git$/i, '');
  }
  const url = (project.repo_url || '').trim();
  if (url) {
    return url
      .replace(/^https:\/\/github\.com\//i, '')
      .replace(/^local:\/\//i, '')
      .replace(/\.git$/i, '');
  }
  return project.repo_id;
}

/**
 * Format an ISO timestamp as a concise human-readable date/time label.
 */
export function formatShortTimestamp(isoString: string | undefined | null): string {
  if (!isoString) return '';
  try {
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) return '';
    return parsed.toLocaleString([], {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}
