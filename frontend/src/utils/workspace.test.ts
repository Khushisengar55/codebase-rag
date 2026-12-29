import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { IngestionStatusResponse, IngestionSummary, SavedProject } from '../types';
import { shouldResetAnalyzerOnProjectDelete } from '../views/AnalyzerView';
import {
  SELECTED_PROJECT_STORAGE_KEY,
  clearIncompatibleSelectedProject,
  clearStoredSelectedProject,
  deriveSidebarWorkspaceStatus,
  readPersistedSelectedProject,
  resolveRestoredProject,
  savePersistedSelectedProject,
} from './workspace';

class MemoryStorage implements Storage {
  private store = new Map<string, string>();

  get length(): number {
    return this.store.size;
  }

  clear(): void {
    this.store.clear();
  }

  getItem(key: string): string | null {
    return this.store.has(key) ? this.store.get(key)! : null;
  }

  key(index: number): string | null {
    return Array.from(this.store.keys())[index] ?? null;
  }

  removeItem(key: string): void {
    this.store.delete(key);
  }

  setItem(key: string, value: string): void {
    this.store.set(key, String(value));
  }
}

function makeProject(
  repoId: string,
  indexingStatus: string = 'completed',
  overrides: Partial<SavedProject> = {}
): SavedProject {
  return {
    id: `proj-${repoId}`,
    repo_id: repoId,
    repo_url: `https://github.com/org/${repoId}.git`,
    display_name: repoId,
    source_mode: 'github',
    indexing_status: indexingStatus,
    total_files_discovered: 10,
    supported_files: 8,
    ignored_files: 2,
    files_processed: 8,
    total_chunks: 20,
    indexed_chunks: indexingStatus === 'completed' ? 20 : 0,
    language_counts: { TypeScript: 8 },
    chat_sessions_count: 1,
    created_at: '2026-12-28T10:00:00Z',
    updated_at: '2026-12-28T10:00:00Z',
    ...overrides,
  };
}

function makeSummary(
  repoId: string,
  indexingStatus: string = 'completed',
  overrides: Partial<IngestionSummary> = {}
): IngestionSummary {
  return {
    repo_id: repoId,
    repo_url: `https://github.com/org/${repoId}.git`,
    total_files_discovered: 10,
    supported_files: 8,
    ignored_files: 2,
    files_processed: 8,
    language_counts: { TypeScript: 8 },
    status: indexingStatus,
    ingestion_status: indexingStatus,
    indexing_status: indexingStatus,
    total_chunks: 20,
    indexed_chunks: indexingStatus === 'completed' ? 20 : 0,
    indexing_error: null,
    error: null,
    ...overrides,
  };
}

function makeJobStatus(
  repoId: string,
  status: IngestionStatusResponse['status'],
  currentStage: IngestionStatusResponse['current_stage'],
  overrides: Partial<IngestionStatusResponse> = {}
): IngestionStatusResponse {
  return {
    repo_id: repoId,
    repo_url: `https://github.com/org/${repoId}.git`,
    current_stage: currentStage,
    status,
    progress_percentage: status === 'completed' ? 100 : status === 'queued' ? 0 : 45,
    processed_files: 4,
    total_files: 8,
    processed_chunks: 10,
    total_chunks: 20,
    indexed_chunks: status === 'completed' ? 20 : 0,
    error_message: null,
    started_at: '2026-12-28T10:00:00Z',
    completed_at: null,
    summary: null,
    ...overrides,
  };
}

describe('CSS tokens and alert/badge styles', () => {
  it('defines .alert-banner.danger alongside .alert-banner.error and adds .badge-neutral without removing existing rules', async () => {
    const fsModuleName = `${'node'}:${'fs'}`;
    const { readFileSync } = (await import(/* @vite-ignore */ fsModuleName)) as {
      readFileSync: (target: URL, encoding: string) => string;
    };
    const css = readFileSync(new URL('../index.css', import.meta.url), 'utf-8');

    expect(css).toMatch(/\.alert-banner\.error,\s*\.alert-banner\.danger\s*\{/);
    expect(css).toContain('border-color: var(--border-rose);');
    expect(css).toContain('background: var(--accent-rose-soft);');
    expect(css).toContain('color: var(--accent-rose);');
    expect(css).toContain('.alert-banner.warning');
    expect(css).toContain('.alert-banner.info');

    expect(css).toMatch(/\.badge-neutral,\s*\.status-badge\.neutral\s*\{/);
    expect(css).toContain('.badge-success');
    expect(css).toContain('.badge-info');
    expect(css).toContain('.badge-warning');
    expect(css).toContain('.badge-danger');
  });
});

describe('deriveSidebarWorkspaceStatus', () => {
  it('tracks live queued, running, cancelling, cancelled, failed, and completed ingestion states', () => {
    expect(deriveSidebarWorkspaceStatus(null, null)).toBeNull();

    const queued = deriveSidebarWorkspaceStatus(
      null,
      makeJobStatus('repo-live', 'queued', 'queued')
    );
    expect(queued).toMatchObject({
      repoId: 'repo-live',
      normalizedState: 'queued',
      badgeClass: 'badge-warning',
      label: 'Queued',
    });

    const running = deriveSidebarWorkspaceStatus(
      makeSummary('repo-old', 'completed'),
      makeJobStatus('repo-live', 'running', 'embedding', { progress_percentage: 62 })
    );
    expect(running).toMatchObject({
      repoId: 'repo-live',
      normalizedState: 'running',
      badgeClass: 'badge-info',
      label: 'Running • 62%',
    });

    const cancelling = deriveSidebarWorkspaceStatus(
      null,
      makeJobStatus('repo-live', 'running', 'cancelling')
    );
    expect(cancelling).toMatchObject({
      normalizedState: 'running',
      badgeClass: 'badge-warning',
      label: 'Cancelling...',
    });

    const cancelled = deriveSidebarWorkspaceStatus(
      null,
      makeJobStatus('repo-live', 'failed', 'cancelled')
    );
    expect(cancelled).toMatchObject({
      normalizedState: 'cancelled',
      badgeClass: 'badge-neutral',
      label: 'Cancelled',
    });

    const failed = deriveSidebarWorkspaceStatus(
      null,
      makeJobStatus('repo-live', 'failed', 'failed')
    );
    expect(failed).toMatchObject({
      normalizedState: 'failed',
      badgeClass: 'badge-danger',
      label: 'Failed',
    });

    const completedSummary = makeSummary('repo-live', 'completed', { indexed_chunks: 42 });
    const completed = deriveSidebarWorkspaceStatus(
      completedSummary,
      makeJobStatus('repo-live', 'completed', 'completed', {
        indexed_chunks: 42,
        summary: completedSummary,
      })
    );
    expect(completed).toMatchObject({
      normalizedState: 'completed',
      badgeClass: 'badge-success',
      label: 'Completed • 42 chunks',
    });
  });

  it('derives status from selected SavedProject summary when no job overrides it', () => {
    expect(
      deriveSidebarWorkspaceStatus(makeSummary('repo-fail', 'failed'))
    ).toMatchObject({
      normalizedState: 'failed',
      badgeClass: 'badge-danger',
      label: 'Failed',
    });

    expect(
      deriveSidebarWorkspaceStatus(makeSummary('repo-pending', 'pending'))
    ).toMatchObject({
      normalizedState: 'queued',
      badgeClass: 'badge-warning',
      label: 'Queued',
    });

    const switchedBackToSaved = deriveSidebarWorkspaceStatus(
      makeSummary('repo-saved', 'completed', { indexed_chunks: 15 }),
      makeJobStatus('repo-other', 'failed', 'failed'),
      true
    );
    expect(switchedBackToSaved).toMatchObject({
      repoId: 'repo-saved',
      normalizedState: 'completed',
      badgeClass: 'badge-success',
      label: 'Completed • 15 chunks',
    });
  });
});

describe('shouldResetAnalyzerOnProjectDelete', () => {
  it('clears AnalyzerView state when the active or displayed deleted project matches, without interrupting another active ingestion', () => {
    // 1. Active completed project deleted while its jobStatus is still visible
    expect(
      shouldResetAnalyzerOnProjectDelete({
        deleted: {
          repoId: 'repo-a',
          repoUrl: 'https://github.com/org/repo-a.git',
          wasActiveRepo: true,
          seq: 1,
        },
        activeJobRepoId: null,
        jobStatusRepoId: 'repo-a',
        currentRepoUrl: 'https://github.com/org/repo-a.git',
      })
    ).toBe(true);

    // 2. Active project deleted with no jobStatus displayed (URL still matches active project)
    expect(
      shouldResetAnalyzerOnProjectDelete({
        deleted: {
          repoId: 'repo-a',
          repoUrl: 'https://github.com/org/repo-a.git',
          wasActiveRepo: true,
          seq: 2,
        },
        activeJobRepoId: null,
        jobStatusRepoId: null,
        currentRepoUrl: 'https://github.com/org/repo-a.git',
      })
    ).toBe(true);

    // 3. Another active ingestion (repo-b) is running when repo-a is deleted -> MUST NOT clear repo-b
    expect(
      shouldResetAnalyzerOnProjectDelete({
        deleted: {
          repoId: 'repo-a',
          repoUrl: 'https://github.com/org/repo-a.git',
          wasActiveRepo: true,
          seq: 3,
        },
        activeJobRepoId: 'repo-b',
        jobStatusRepoId: 'repo-b',
        currentRepoUrl: 'https://github.com/org/repo-b.git',
      })
    ).toBe(false);

    // 4. Stale completed jobStatus for repo-a shown while repo-b was activeRepo, and repo-a is deleted -> clears stale banner
    expect(
      shouldResetAnalyzerOnProjectDelete({
        deleted: {
          repoId: 'repo-a',
          repoUrl: 'https://github.com/org/repo-a.git',
          wasActiveRepo: false,
          seq: 4,
        },
        activeJobRepoId: null,
        jobStatusRepoId: 'repo-a',
        currentRepoUrl: 'https://github.com/org/repo-b.git',
      })
    ).toBe(true);
  });
});

describe('Per-user selected project persistence & refresh restoration', () => {
  beforeEach(() => {
    const localMock = new MemoryStorage();
    vi.stubGlobal('window', { localStorage: localMock });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('restores the user last explicitly selected project even if another project was updated more recently', () => {
    const projects = [
      makeProject('repo-most-recent', 'completed', { updated_at: '2026-12-28T12:00:00Z' }),
      makeProject('repo-explicit-pick', 'completed', { updated_at: '2026-12-28T09:00:00Z' }),
    ];

    savePersistedSelectedProject('user-1', 'repo-explicit-pick');
    const preferred = readPersistedSelectedProject('user-1');
    expect(preferred).toBe('repo-explicit-pick');

    const restored = resolveRestoredProject(projects, preferred);
    expect(restored.selected?.repo_id).toBe('repo-explicit-pick');
    expect(restored.shouldClearStored).toBe(false);
  });

  it('does not select a deleted project and clears stale stored selection', () => {
    const projects = [makeProject('repo-remaining', 'completed')];
    savePersistedSelectedProject('user-1', 'repo-deleted');

    const resolved = resolveRestoredProject(projects, readPersistedSelectedProject('user-1'));
    expect(resolved.selected?.repo_id).toBe('repo-remaining');
    expect(resolved.shouldClearStored).toBe(true);

    const emptyResolved = resolveRestoredProject([], 'repo-deleted');
    expect(emptyResolved.selected).toBeNull();
    expect(emptyResolved.shouldClearStored).toBe(true);
  });

  it('isolates selected project per user across logout and account switches', () => {
    savePersistedSelectedProject('user-alice', 'repo-alice-1');

    // User Bob must never inherit Alice's persisted project
    expect(readPersistedSelectedProject('user-bob')).toBeNull();
    expect(window.localStorage.getItem(SELECTED_PROJECT_STORAGE_KEY)).toBeNull();

    // User switch cleanup clears foreign records
    savePersistedSelectedProject('user-alice', 'repo-alice-2');
    clearIncompatibleSelectedProject('user-bob');
    expect(window.localStorage.getItem(SELECTED_PROJECT_STORAGE_KEY)).toBeNull();

    // Explicit logout cleanup removes selection
    savePersistedSelectedProject('user-bob', 'repo-bob-1');
    clearStoredSelectedProject();
    expect(readPersistedSelectedProject('user-bob')).toBeNull();

    // Malformed storage fails safely without crashing
    window.localStorage.setItem(SELECTED_PROJECT_STORAGE_KEY, '{broken-json');
    expect(readPersistedSelectedProject('user-bob')).toBeNull();
  });
});
