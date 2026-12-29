import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Sidebar, SidebarNavId } from './components/Sidebar';
import { Header, ThemeMode } from './components/Header';
import { NeuralBackdrop } from './components/NeuralBackdrop';
import { DashboardView } from './views/DashboardView';
import {
  AnalyzerView,
  clearPersistedIngestionJob,
  readPersistedIngestionJob,
  type DeletedProjectNotice,
} from './views/AnalyzerView';
import { ChatView } from './views/ChatView';
import { ExplorerView } from './views/ExplorerView';
import { AuthView, parseAuthRouteFromUrl } from './views/AuthView';
import {
  AuthProvider,
  clearIncompatibleActiveIngestion,
  useAuth,
} from './context/AuthContext';
import {
  AuthViewMode,
  ExplorerFocusSection,
  NavTab,
  IngestionSummary,
  IngestionStatusResponse,
  ChatMessage,
  ChatSession,
  Citation,
  SavedProject,
  SearchMode,
} from './types';

export function mapNavToExplorerFocusSection(nav: SidebarNavId): ExplorerFocusSection {
  switch (nav) {
    case 'graph':
      return 'graph';
    case 'impact':
      return 'impact';
    case 'review':
      return 'review';
    case 'explorer':
    default:
      return 'explorer';
  }
}

export function shouldScrollToPageTopOnNav(nav: SidebarNavId): boolean {
  return (
    nav !== 'evaluation' &&
    nav !== 'graph' &&
    nav !== 'impact' &&
    nav !== 'review'
  );
}
import { apiClient, ApiError } from './api/client';
import {
  ChatCancelReason,
  cancelIsolatedChatRequest,
  dropKeysForRepo,
  dropSingleKey,
  executeIsolatedChatRequest,
  hasInFlightSessionForRepo,
  isSessionKeyForRepo,
  makeChatSessionKey,
  mergeRestoredSessionMessages,
  promoteDraftSessionMessages,
} from './utils/chatSessionState';
import {
  chatSessionMessageToChatMessage,
  clearIncompatibleSelectedProject,
  clearStoredSelectedProject,
  readPersistedSelectedProject,
  resolveRestoredProject,
  savePersistedSelectedProject,
  savedProjectToIngestionSummary,
} from './utils/workspace';

const THEME_STORAGE_KEY = 'codebase-rag-theme';

function readInitialTheme(): ThemeMode {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') {
      return attr;
    }
  }
  return 'dark';
}

function mapNavToCoreView(nav: SidebarNavId): NavTab {
  switch (nav) {
    case 'dashboard':
    case 'evaluation':
      return 'dashboard';
    case 'analyzer':
      return 'analyzer';
    case 'chat':
      return 'chat';
    case 'explorer':
    case 'graph':
    case 'impact':
    case 'review':
      return 'explorer';
  }
}

const AppContent: React.FC = () => {
  const { user, isAuthenticated, logout } = useAuth();
  const [initialAuthRoute] = useState(() =>
    typeof window !== 'undefined'
      ? parseAuthRouteFromUrl(window.location.search, window.location.pathname)
      : { mode: null, token: '' }
  );
  const [authMode, setAuthMode] = useState<AuthViewMode>(initialAuthRoute.mode ?? 'login');
  const [resetToken, setResetToken] = useState<string>(initialAuthRoute.token);
  const [forceResetScreen, setForceResetScreen] = useState<boolean>(
    initialAuthRoute.mode === 'reset-password' && Boolean(initialAuthRoute.token)
  );
  const [activeNav, setActiveNav] = useState<SidebarNavId>('dashboard');
  const [explorerFocusTick, setExplorerFocusTick] = useState(0);
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [activeRepo, setActiveRepo] = useState<IngestionSummary | null>(null);
  const [activeIngestionJob, setActiveIngestionJob] = useState<IngestionStatusResponse | null>(null);
  const [preferSavedRepoStatus, setPreferSavedRepoStatus] = useState(false);
  const [lastDeletedProject, setLastDeletedProject] = useState<DeletedProjectNotice | null>(null);
  const [savedProjects, setSavedProjects] = useState<SavedProject[]>([]);
  const [isLoadingProjects, setIsLoadingProjects] = useState(false);
  const [projectsError, setProjectsError] = useState<string | null>(null);
  const [deletingRepoId, setDeletingRepoId] = useState<string | null>(null);
  const [chatHistoryBySession, setChatHistoryBySession] = useState<Record<string, ChatMessage[]>>({});
  const [chatSessionsByRepo, setChatSessionsByRepo] = useState<Record<string, ChatSession[]>>({});
  const [activeSessionIdByRepo, setActiveSessionIdByRepo] = useState<Record<string, string | null>>({});
  const [sessionsLoadingByRepo, setSessionsLoadingByRepo] = useState<Record<string, boolean>>({});
  const [sessionsErrorByRepo, setSessionsErrorByRepo] = useState<Record<string, string | null>>({});
  const [messagesLoadingBySession, setMessagesLoadingBySession] = useState<Record<string, boolean>>({});
  const [sessionActionErrorByRepo, setSessionActionErrorByRepo] = useState<Record<string, string | null>>({});
  const [loadingBySession, setLoadingBySession] = useState<Record<string, boolean>>({});
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const inFlightChatKeysRef = useRef<Set<string>>(new Set());
  const chatAbortControllersRef = useRef<Map<string, AbortController>>(new Map());
  const chatCancelReasonsRef = useRef<WeakMap<AbortController, ChatCancelReason>>(new WeakMap());
  const sessionVersionsRef = useRef<Map<string, number>>(new Map());
  const deletedRepoIdsRef = useRef<Set<string>>(new Set());
  const isMountedRef = useRef(true);
  const prevUserIdRef = useRef<string | null>(null);
  const currentUserIdRef = useRef<string | null>(user?.id ?? null);
  const activeRepoIdRef = useRef<string | null>(null);
  const activeSessionIdRef = useRef<Record<string, string | null>>({});
  const loadedSessionReposRef = useRef<Set<string>>(new Set());

  currentUserIdRef.current = user?.id ?? null;
  activeRepoIdRef.current = activeRepo?.repo_id ?? null;
  activeSessionIdRef.current = activeSessionIdByRepo;

  const activeCoreView = mapNavToCoreView(activeNav);

  const abortAllChatRequests = useCallback(() => {
    for (const key of Array.from(chatAbortControllersRef.current.keys())) {
      cancelIsolatedChatRequest({
        sessionKey: key,
        reason: 'system',
        inFlightKeys: inFlightChatKeysRef.current,
        abortControllers: chatAbortControllersRef.current,
        cancelReasons: chatCancelReasonsRef.current,
      });
    }
    inFlightChatKeysRef.current.clear();
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      abortAllChatRequests();
    };
  }, [abortAllChatRequests]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handlePopState = () => {
      const parsed = parseAuthRouteFromUrl(window.location.search, window.location.pathname);
      if (parsed.mode) {
        setAuthMode(parsed.mode);
      }
      if (parsed.token) {
        setResetToken(parsed.token);
        if (parsed.mode === 'reset-password') {
          setForceResetScreen(true);
        }
      }
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const resetWorkspaceSessionState = () => {
    clearPersistedIngestionJob();
    clearStoredSelectedProject();
    abortAllChatRequests();
    sessionVersionsRef.current.clear();
    deletedRepoIdsRef.current.clear();
    loadedSessionReposRef.current.clear();
    activeRepoIdRef.current = null;
    activeSessionIdRef.current = {};
    setActiveRepo(null);
    setActiveIngestionJob(null);
    setPreferSavedRepoStatus(false);
    setLastDeletedProject(null);
    setSavedProjects([]);
    setIsLoadingProjects(false);
    setProjectsError(null);
    setDeletingRepoId(null);
    setChatHistoryBySession({});
    setChatSessionsByRepo({});
    setActiveSessionIdByRepo({});
    setSessionsLoadingByRepo({});
    setSessionsErrorByRepo({});
    setMessagesLoadingBySession({});
    setSessionActionErrorByRepo({});
    setLoadingBySession({});
    setSelectedCitation(null);
    setActiveNav('dashboard');
    setMobileSidebarOpen(false);
  };

  const handleSelectChatSession = useCallback(async (repoId: string, sessionId: string) => {
    const requestUserId = currentUserIdRef.current;
    const sessionKey = makeChatSessionKey(repoId, sessionId);
    if (!requestUserId || !sessionKey) return;

    activeSessionIdRef.current = { ...activeSessionIdRef.current, [repoId]: sessionId };
    setActiveSessionIdByRepo((prev) => ({ ...prev, [repoId]: sessionId }));
    setMessagesLoadingBySession((prev) => ({ ...prev, [sessionKey]: true }));
    setSessionActionErrorByRepo((prev) => ({ ...prev, [repoId]: null }));

    const versionBeforeFetch = sessionVersionsRef.current.get(sessionKey) ?? 0;

    try {
      const detail = await apiClient.getChatSession(sessionId);
      if (
        !isMountedRef.current ||
        currentUserIdRef.current !== requestUserId ||
        deletedRepoIdsRef.current.has(repoId)
      ) {
        return;
      }

      if ((sessionVersionsRef.current.get(sessionKey) ?? 0) !== versionBeforeFetch) {
        return;
      }

      const restoredMessages = detail.messages.map(chatSessionMessageToChatMessage);
      const isRequestInFlight = inFlightChatKeysRef.current.has(sessionKey);
      setChatHistoryBySession((prev) => ({
        ...prev,
        [sessionKey]: mergeRestoredSessionMessages(
          restoredMessages,
          prev[sessionKey] || [],
          isRequestInFlight
        ),
      }));
    } catch (err: any) {
      if (
        !isMountedRef.current ||
        currentUserIdRef.current !== requestUserId ||
        deletedRepoIdsRef.current.has(repoId)
      ) {
        return;
      }
      if (activeSessionIdRef.current[repoId] !== sessionId) return;
      setSessionActionErrorByRepo((prev) => ({
        ...prev,
        [repoId]: err instanceof ApiError ? err.message : 'Failed to load conversation history.',
      }));
    } finally {
      if (isMountedRef.current && currentUserIdRef.current === requestUserId) {
        setMessagesLoadingBySession((prev) => ({ ...prev, [sessionKey]: false }));
      }
    }
  }, []);

  const loadChatSessionsForRepo = useCallback(
    async (repoId: string, options: { autoSelectLatest?: boolean } = {}) => {
      const requestUserId = currentUserIdRef.current;
      if (!requestUserId) return;

      setSessionsLoadingByRepo((prev) => ({ ...prev, [repoId]: true }));
      setSessionsErrorByRepo((prev) => ({ ...prev, [repoId]: null }));

      try {
        const res = await apiClient.listChatSessions(repoId);
        if (
          !isMountedRef.current ||
          currentUserIdRef.current !== requestUserId ||
          deletedRepoIdsRef.current.has(repoId)
        ) {
          return;
        }

        setChatSessionsByRepo((prev) => ({
          ...prev,
          [repoId]: res.sessions,
        }));

        if (
          options.autoSelectLatest &&
          !activeSessionIdRef.current[repoId] &&
          res.sessions.length > 0 &&
          !hasInFlightSessionForRepo(inFlightChatKeysRef.current, repoId)
        ) {
          void handleSelectChatSession(repoId, res.sessions[0].id);
        }
      } catch (err: any) {
        if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;
        setSessionsErrorByRepo((prev) => ({
          ...prev,
          [repoId]: err instanceof ApiError ? err.message : 'Failed to load saved conversations.',
        }));
      } finally {
        if (isMountedRef.current && currentUserIdRef.current === requestUserId) {
          setSessionsLoadingByRepo((prev) => ({ ...prev, [repoId]: false }));
        }
      }
    },
    [handleSelectChatSession]
  );

  const refreshSavedProjects = useCallback(async (autoSelectIfEmpty = false) => {
    const requestUserId = currentUserIdRef.current;
    if (!requestUserId) return;

    setIsLoadingProjects(true);
    setProjectsError(null);
    try {
      const res = await apiClient.listSavedProjects();
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;

      setSavedProjects(res.projects);

      if (autoSelectIfEmpty && !activeRepoIdRef.current && res.projects.length > 0) {
        const hasActiveSavedJob = Boolean(readPersistedIngestionJob(requestUserId));
        if (!hasActiveSavedJob) {
          const preferredRepoId = readPersistedSelectedProject(requestUserId);
          const { selected, shouldClearStored } = resolveRestoredProject(
            res.projects,
            preferredRepoId
          );
          if (shouldClearStored) {
            clearStoredSelectedProject();
          }
          if (selected) {
            const summary = savedProjectToIngestionSummary(selected);
            activeRepoIdRef.current = summary.repo_id;
            setActiveRepo(summary);
            setPreferSavedRepoStatus(true);
          }
        }
      }
    } catch (err: any) {
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;
      setProjectsError(err instanceof ApiError ? err.message : 'Failed to load saved projects.');
    } finally {
      if (isMountedRef.current && currentUserIdRef.current === requestUserId) {
        setIsLoadingProjects(false);
      }
    }
  }, []);

  useEffect(() => {
    const currentUserId = user?.id ?? null;
    if (prevUserIdRef.current !== currentUserId) {
      if (prevUserIdRef.current !== null) {
        resetWorkspaceSessionState();
      } else if (currentUserId !== null) {
        clearIncompatibleActiveIngestion(currentUserId);
        clearIncompatibleSelectedProject(currentUserId);
      }
      prevUserIdRef.current = currentUserId;
    }
    if (isAuthenticated && currentUserId) {
      void refreshSavedProjects(true);
    }
  }, [isAuthenticated, user?.id, refreshSavedProjects]);

  useEffect(() => {
    if (!isAuthenticated || !user?.id || !activeRepo || activeRepo.indexing_status !== 'completed') {
      return;
    }
    if (loadedSessionReposRef.current.has(activeRepo.repo_id)) {
      return;
    }
    loadedSessionReposRef.current.add(activeRepo.repo_id);
    void loadChatSessionsForRepo(activeRepo.repo_id, { autoSelectLatest: true });
  }, [isAuthenticated, user?.id, activeRepo?.repo_id, activeRepo?.indexing_status, loadChatSessionsForRepo]);

  useEffect(() => {
    let cancelled = false;
    apiClient
      .getHealth()
      .then((res) => {
        if (!cancelled && isMountedRef.current) {
          setBackendHealthy(res.status === 'ok');
        }
      })
      .catch(() => {
        if (!cancelled && isMountedRef.current) {
          setBackendHealthy(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleToggleTheme = () => {
    const nextTheme: ThemeMode = theme === 'dark' ? 'light' : 'dark';
    setTheme(nextTheme);
    if (typeof document !== 'undefined') {
      document.documentElement.setAttribute('data-theme', nextTheme);
      document.documentElement.style.colorScheme = nextTheme;
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, nextTheme);
    } catch {
      // Safe fallback when storage is unavailable
    }
  };

  const handleSelectNav = (nav: SidebarNavId) => {
    setActiveNav(nav);
    if (mapNavToCoreView(nav) === 'explorer') {
      setExplorerFocusTick((prev) => prev + 1);
    }
    if (shouldScrollToPageTopOnNav(nav)) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const handleNavigateCoreTab = (tab: NavTab) => {
    setActiveNav(tab);
  };

  const handleJobStatusChange = useCallback((status: IngestionStatusResponse | null) => {
    setActiveIngestionJob(status);
    if (status !== null) {
      setPreferSavedRepoStatus(false);
    }
  }, []);

  const handleIngestSuccess = (summary: IngestionSummary) => {
    if (summary.indexing_status === 'completed') {
      deletedRepoIdsRef.current.delete(summary.repo_id);
      loadedSessionReposRef.current.delete(summary.repo_id);
      activeRepoIdRef.current = summary.repo_id;
      setActiveRepo(summary);
      setPreferSavedRepoStatus(false);
      if (currentUserIdRef.current) {
        savePersistedSelectedProject(currentUserIdRef.current, summary.repo_id);
      }
      setSelectedCitation(null);
      setActiveNav('dashboard');
      void refreshSavedProjects(false);
    }
  };

  const handleSelectSavedProject = (project: SavedProject) => {
    const summary = savedProjectToIngestionSummary(project);
    activeRepoIdRef.current = summary.repo_id;
    setActiveRepo(summary);
    setPreferSavedRepoStatus(true);
    setActiveIngestionJob((prev) => {
      if (!prev) return null;
      const isActive = prev.status === 'queued' || prev.status === 'running';
      if (!isActive && prev.repo_id !== summary.repo_id) {
        return null;
      }
      return prev;
    });
    if (currentUserIdRef.current) {
      savePersistedSelectedProject(currentUserIdRef.current, summary.repo_id);
    }
    setSelectedCitation(null);
  };

  const handleDeleteSavedProject = async (repoId: string) => {
    const requestUserId = currentUserIdRef.current;
    if (!requestUserId) return;

    const deletedProjectUrl = savedProjects.find((p) => p.repo_id === repoId)?.repo_url;
    setDeletingRepoId(repoId);
    try {
      await apiClient.deleteSavedProject(repoId);
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;

      const wasActiveRepo = activeRepoIdRef.current === repoId;
      deletedRepoIdsRef.current.add(repoId);
      loadedSessionReposRef.current.delete(repoId);
      for (const key of Array.from(chatAbortControllersRef.current.keys())) {
        if (isSessionKeyForRepo(key, repoId)) {
          cancelIsolatedChatRequest({
            sessionKey: key,
            reason: 'system',
            inFlightKeys: inFlightChatKeysRef.current,
            abortControllers: chatAbortControllersRef.current,
            cancelReasons: chatCancelReasonsRef.current,
          });
        }
      }
      for (const key of Array.from(inFlightChatKeysRef.current)) {
        if (isSessionKeyForRepo(key, repoId)) {
          inFlightChatKeysRef.current.delete(key);
        }
      }
      for (const key of Array.from(sessionVersionsRef.current.keys())) {
        if (isSessionKeyForRepo(key, repoId)) {
          sessionVersionsRef.current.delete(key);
        }
      }

      setSavedProjects((prev) => prev.filter((p) => p.repo_id !== repoId));

      const dropRepoKey = <T,>(record: Record<string, T>): Record<string, T> => {
        const next = { ...record };
        delete next[repoId];
        return next;
      };
      const nextSessionIds = { ...activeSessionIdRef.current };
      delete nextSessionIds[repoId];
      activeSessionIdRef.current = nextSessionIds;

      setChatHistoryBySession((prev) => dropKeysForRepo(prev, repoId));
      setChatSessionsByRepo(dropRepoKey);
      setActiveSessionIdByRepo(dropRepoKey);
      setSessionsLoadingByRepo(dropRepoKey);
      setSessionsErrorByRepo(dropRepoKey);
      setMessagesLoadingBySession((prev) => dropKeysForRepo(prev, repoId));
      setSessionActionErrorByRepo(dropRepoKey);
      setLoadingBySession((prev) => dropKeysForRepo(prev, repoId));

      try {
        const rawJob = window.sessionStorage.getItem('codebase-rag-active-ingestion');
        if (rawJob) {
          const parsed = JSON.parse(rawJob);
          if (parsed?.repo_id === repoId) {
            clearPersistedIngestionJob();
          }
        }
      } catch {
        // Ignore malformed storage values
      }

      if (readPersistedSelectedProject(requestUserId) === repoId) {
        clearStoredSelectedProject();
      }

      if (wasActiveRepo) {
        activeRepoIdRef.current = null;
        setActiveRepo(null);
        setSelectedCitation(null);
      }

      setActiveIngestionJob((prev) => {
        if (prev && prev.repo_id === repoId) {
          return null;
        }
        return prev;
      });
      setLastDeletedProject((prev) => ({
        repoId,
        repoUrl: deletedProjectUrl,
        wasActiveRepo,
        seq: (prev?.seq ?? 0) + 1,
      }));
    } finally {
      if (isMountedRef.current) {
        setDeletingRepoId(null);
      }
    }
  };

  const handleCreateChatSession = async (repoId: string, title?: string) => {
    const requestUserId = currentUserIdRef.current;
    if (!requestUserId) return;

    setSessionActionErrorByRepo((prev) => ({ ...prev, [repoId]: null }));
    try {
      const created = await apiClient.createChatSession(repoId, title);
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;

      activeSessionIdRef.current = { ...activeSessionIdRef.current, [repoId]: created.id };
      setChatSessionsByRepo((prev) => ({
        ...prev,
        [repoId]: [created, ...(prev[repoId] || []).filter((s) => s.id !== created.id)],
      }));
      setActiveSessionIdByRepo((prev) => ({ ...prev, [repoId]: created.id }));
      const createdKey = makeChatSessionKey(repoId, created.id);
      if (createdKey) {
        setChatHistoryBySession((prev) => ({ ...prev, [createdKey]: prev[createdKey] || [] }));
      }
      void refreshSavedProjects(false);
    } catch (err: any) {
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;
      setSessionActionErrorByRepo((prev) => ({
        ...prev,
        [repoId]: err instanceof ApiError ? err.message : 'Failed to create conversation.',
      }));
    }
  };

  const handleRenameChatSession = async (repoId: string, sessionId: string, newTitle: string) => {
    const requestUserId = currentUserIdRef.current;
    if (!requestUserId) return;

    setSessionActionErrorByRepo((prev) => ({ ...prev, [repoId]: null }));
    try {
      const updated = await apiClient.renameChatSession(sessionId, newTitle);
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;

      setChatSessionsByRepo((prev) => ({
        ...prev,
        [repoId]: (prev[repoId] || []).map((s) => (s.id === sessionId ? updated : s)),
      }));
    } catch (err: any) {
      if (isMountedRef.current && currentUserIdRef.current === requestUserId) {
        setSessionActionErrorByRepo((prev) => ({
          ...prev,
          [repoId]: err instanceof ApiError ? err.message : 'Failed to rename conversation.',
        }));
      }
      throw err;
    }
  };

  const handleDeleteChatSession = async (repoId: string, sessionId: string) => {
    const requestUserId = currentUserIdRef.current;
    if (!requestUserId) return;

    setSessionActionErrorByRepo((prev) => ({ ...prev, [repoId]: null }));
    try {
      await apiClient.deleteChatSession(sessionId);
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;

      const remaining = (chatSessionsByRepo[repoId] || []).filter((s) => s.id !== sessionId);
      setChatSessionsByRepo((prev) => ({
        ...prev,
        [repoId]: remaining,
      }));

      const deletedKey = makeChatSessionKey(repoId, sessionId);
      if (deletedKey) {
        cancelIsolatedChatRequest({
          sessionKey: deletedKey,
          reason: 'system',
          inFlightKeys: inFlightChatKeysRef.current,
          abortControllers: chatAbortControllersRef.current,
          cancelReasons: chatCancelReasonsRef.current,
        });
        sessionVersionsRef.current.delete(deletedKey);
        setChatHistoryBySession((prev) => dropSingleKey(prev, deletedKey));
        setLoadingBySession((prev) => dropSingleKey(prev, deletedKey));
        setMessagesLoadingBySession((prev) => dropSingleKey(prev, deletedKey));
      }

      if (activeSessionIdRef.current[repoId] === sessionId) {
        if (remaining.length > 0) {
          await handleSelectChatSession(repoId, remaining[0].id);
        } else {
          activeSessionIdRef.current = { ...activeSessionIdRef.current, [repoId]: null };
          setActiveSessionIdByRepo((prev) => ({ ...prev, [repoId]: null }));
          const draftKey = makeChatSessionKey(repoId, null);
          if (draftKey) {
            setChatHistoryBySession((prev) => ({ ...prev, [draftKey]: prev[draftKey] || [] }));
          }
        }
      }
      void refreshSavedProjects(false);
    } catch (err: any) {
      if (!isMountedRef.current || currentUserIdRef.current !== requestUserId) return;
      setSessionActionErrorByRepo((prev) => ({
        ...prev,
        [repoId]: err instanceof ApiError ? err.message : 'Failed to delete conversation.',
      }));
    }
  };

  const handleCancelChatRequest = () => {
    const repoId = activeRepoIdRef.current;
    if (!repoId) return;
    const sessionId = activeSessionIdRef.current[repoId] ?? null;
    const sessionKey = makeChatSessionKey(repoId, sessionId);
    if (!sessionKey) return;

    cancelIsolatedChatRequest({
      sessionKey,
      reason: 'user',
      inFlightKeys: inFlightChatKeysRef.current,
      abortControllers: chatAbortControllersRef.current,
      cancelReasons: chatCancelReasonsRef.current,
      setSessionLoading: (key, loading) => {
        if (!isMountedRef.current) return;
        setLoadingBySession((prev) => ({ ...prev, [key]: loading }));
      },
    });
  };

  const handleSendMessage = async (question: string, overrideSearchMode?: SearchMode) => {
    if (!activeRepo || activeRepo.indexing_status !== 'completed') return;

    const targetRepoId = activeRepo.repo_id;
    const requestUserId = currentUserIdRef.current;
    if (!requestUserId) return;

    const startingSessionId = activeSessionIdRef.current[targetRepoId] ?? null;
    const activeMode = overrideSearchMode ?? searchMode;

    await executeIsolatedChatRequest({
      repoId: targetRepoId,
      sessionId: startingSessionId,
      question,
      searchMode: activeMode,
      requestUserId,
      inFlightKeys: inFlightChatKeysRef.current,
      abortControllers: chatAbortControllersRef.current,
      cancelReasons: chatCancelReasonsRef.current,
      sessionVersions: sessionVersionsRef.current,
      isMounted: () => isMountedRef.current,
      getCurrentUserId: () => currentUserIdRef.current,
      isRepoValid: (rid) => !deletedRepoIdsRef.current.has(rid),
      getActiveSessionId: (rid) => activeSessionIdRef.current[rid] ?? null,
      setActiveSessionId: (rid, sid) => {
        activeSessionIdRef.current = {
          ...activeSessionIdRef.current,
          [rid]: sid,
        };
        setActiveSessionIdByRepo((prev) => ({
          ...prev,
          [rid]: sid,
        }));
      },
      setSessionLoading: (key, loading) => {
        setLoadingBySession((prev) => ({ ...prev, [key]: loading }));
      },
      updateSessionMessages: (key, updater) => {
        setChatHistoryBySession((prev) => ({
          ...prev,
          [key]: updater(prev[key] || []),
        }));
      },
      moveDraftMessagesToSession: (
        draftKey,
        resolvedKey,
        pendingUserMsgId,
        finalizedUserMsg,
        botMsg
      ) => {
        setChatHistoryBySession((prev) =>
          promoteDraftSessionMessages(
            prev,
            draftKey,
            resolvedKey,
            pendingUserMsgId,
            finalizedUserMsg,
            botMsg
          )
        );
      },
      sendChatRequest: ({ repoId, question: q, searchMode: mode, sessionId, signal }) =>
        apiClient.sendChatMessage(repoId, q, undefined, mode, sessionId, signal),
      onRefreshSessions: (rid) => {
        void loadChatSessionsForRepo(rid, { autoSelectLatest: false });
      },
      onRefreshProjects: () => {
        void refreshSavedProjects(false);
      },
    });
  };

  const currentRepoId = activeRepo?.repo_id ?? null;
  const currentChatSessions = currentRepoId ? chatSessionsByRepo[currentRepoId] || [] : [];
  const currentActiveSessionId = currentRepoId ? activeSessionIdByRepo[currentRepoId] ?? null : null;
  const currentSessionKey = currentRepoId
    ? makeChatSessionKey(currentRepoId, currentActiveSessionId)
    : null;
  const currentChatMessages = currentSessionKey
    ? chatHistoryBySession[currentSessionKey] || []
    : [];
  const isSessionsLoading = Boolean(currentRepoId && sessionsLoadingByRepo[currentRepoId]);
  const currentSessionsError = currentRepoId ? sessionsErrorByRepo[currentRepoId] ?? null : null;
  const isMessagesLoading = Boolean(
    currentSessionKey && messagesLoadingBySession[currentSessionKey]
  );
  const currentSessionActionError = currentRepoId
    ? sessionActionErrorByRepo[currentRepoId] ?? null
    : null;
  const isChatLoading = Boolean(currentSessionKey && loadingBySession[currentSessionKey]);

  const handleSelectCitation = (citation: Citation) => {
    setSelectedCitation(citation);
    setActiveNav('explorer');
    setExplorerFocusTick((prev) => prev + 1);
  };

  const handleLogout = () => {
    resetWorkspaceSessionState();
    setForceResetScreen(false);
    setResetToken('');
    setAuthMode('login');
    logout();
  };

  if (!isAuthenticated || forceResetScreen) {
    return (
      <AuthView
        mode={authMode}
        onModeChange={setAuthMode}
        initialResetToken={resetToken}
        theme={theme}
        onToggleTheme={handleToggleTheme}
        backendHealthy={backendHealthy}
        onResetCompleted={() => {
          resetWorkspaceSessionState();
          setForceResetScreen(false);
          setResetToken('');
          setAuthMode('login');
        }}
      />
    );
  }

  return (
    <div className="app-container">
      <NeuralBackdrop variant="workspace" />
      <Sidebar
        activeNav={activeNav}
        onSelectNav={handleSelectNav}
        activeRepo={activeRepo}
        activeIngestionJob={activeIngestionJob}
        preferSavedRepoStatus={preferSavedRepoStatus}
        backendHealthy={backendHealthy}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        user={user}
        onLogout={handleLogout}
        savedProjects={savedProjects}
        isLoadingProjects={isLoadingProjects}
        projectsError={projectsError}
        onSelectProject={handleSelectSavedProject}
        onRefreshProjects={() => void refreshSavedProjects(false)}
      />

      <div className="main-wrapper">
        <Header
          activeNav={activeNav}
          activeRepo={activeRepo}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          backendHealthy={backendHealthy}
          onToggleMobile={() => setMobileSidebarOpen((prev) => !prev)}
          user={user}
          onLogout={handleLogout}
        />

        <main className="content-body">
          {/* Keep all 4 core views persistently mounted so state & polling survive navigation */}
          <div style={{ display: activeCoreView === 'dashboard' ? 'block' : 'none' }}>
            <DashboardView
              key={user?.id ?? 'anon'}
              activeRepo={activeRepo}
              onNavigate={handleNavigateCoreTab}
              focusSection={activeNav === 'evaluation' ? 'evaluation' : 'overview'}
              savedProjects={savedProjects}
              isLoadingProjects={isLoadingProjects}
              projectsError={projectsError}
              deletingRepoId={deletingRepoId}
              onSelectProject={handleSelectSavedProject}
              onDeleteProject={handleDeleteSavedProject}
              onRefreshProjects={() => void refreshSavedProjects(false)}
            />
          </div>

          <div style={{ display: activeCoreView === 'analyzer' ? 'block' : 'none' }}>
            <AnalyzerView
              key={user?.id ?? 'anon'}
              activeRepo={activeRepo}
              onIngestSuccess={handleIngestSuccess}
              onJobStatusChange={handleJobStatusChange}
              lastDeletedProject={lastDeletedProject}
              currentUserId={user?.id}
            />
          </div>

          <div style={{ display: activeCoreView === 'chat' ? 'block' : 'none' }}>
            <ChatView
              key={user?.id ?? 'anon'}
              activeRepo={activeRepo}
              messages={currentChatMessages}
              onSendMessage={handleSendMessage}
              onCancelRequest={handleCancelChatRequest}
              isLoading={isChatLoading}
              searchMode={searchMode}
              onSearchModeChange={setSearchMode}
              onSelectCitation={handleSelectCitation}
              sessions={currentChatSessions}
              activeSessionId={currentActiveSessionId}
              isLoadingSessions={isSessionsLoading}
              sessionsError={currentSessionsError}
              isLoadingMessages={isMessagesLoading}
              sessionActionError={currentSessionActionError}
              onCreateSession={
                currentRepoId ? (title) => handleCreateChatSession(currentRepoId, title) : undefined
              }
              onSelectSession={
                currentRepoId ? (sid) => handleSelectChatSession(currentRepoId, sid) : undefined
              }
              onRenameSession={
                currentRepoId
                  ? (sid, newTitle) => handleRenameChatSession(currentRepoId, sid, newTitle)
                  : undefined
              }
              onDeleteSession={
                currentRepoId ? (sid) => handleDeleteChatSession(currentRepoId, sid) : undefined
              }
              onRefreshSessions={
                currentRepoId
                  ? () => loadChatSessionsForRepo(currentRepoId, { autoSelectLatest: false })
                  : undefined
              }
            />
          </div>

          <div style={{ display: activeCoreView === 'explorer' ? 'block' : 'none' }}>
            <ExplorerView
              key={user?.id ?? 'anon'}
              activeRepo={activeRepo}
              selectedCitation={selectedCitation}
              onSelectCitation={setSelectedCitation}
              focusSection={mapNavToExplorerFocusSection(activeNav)}
              focusRequestId={explorerFocusTick}
            />
          </div>
        </main>
      </div>
    </div>
  );
};

export const App: React.FC = () => (
  <AuthProvider>
    <AppContent />
  </AuthProvider>
);

export default App;
