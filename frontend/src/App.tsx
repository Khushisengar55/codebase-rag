import React, { useEffect, useRef, useState } from 'react';
import { Sidebar, SidebarNavId } from './components/Sidebar';
import { Header, ThemeMode } from './components/Header';
import { NeuralBackdrop } from './components/NeuralBackdrop';
import { DashboardView } from './views/DashboardView';
import { AnalyzerView } from './views/AnalyzerView';
import { ChatView } from './views/ChatView';
import { ExplorerView } from './views/ExplorerView';
import { AuthView, parseAuthRouteFromUrl } from './views/AuthView';
import { AuthProvider, useAuth } from './context/AuthContext';
import { AuthViewMode, NavTab, IngestionSummary, ChatMessage, Citation, SearchMode } from './types';
import { apiClient, ApiError } from './api/client';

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
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [activeRepo, setActiveRepo] = useState<IngestionSummary | null>(null);
  const [chatHistoryByRepo, setChatHistoryByRepo] = useState<Record<string, ChatMessage[]>>({});
  const [loadingByRepo, setLoadingByRepo] = useState<Record<string, boolean>>({});
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const inFlightReposRef = useRef<Set<string>>(new Set());
  const isMountedRef = useRef(true);
  const prevUserIdRef = useRef<string | null>(null);

  const activeCoreView = mapNavToCoreView(activeNav);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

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

  useEffect(() => {
    const currentUserId = user?.id ?? null;
    if (prevUserIdRef.current !== currentUserId) {
      if (prevUserIdRef.current !== null) {
        inFlightReposRef.current.clear();
        setActiveRepo(null);
        setChatHistoryByRepo({});
        setLoadingByRepo({});
        setSelectedCitation(null);
        setActiveNav('dashboard');
      }
      prevUserIdRef.current = currentUserId;
    }
  }, [user?.id]);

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
    if (nav !== 'evaluation') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const handleNavigateCoreTab = (tab: NavTab) => {
    setActiveNav(tab);
  };

  const handleIngestSuccess = (summary: IngestionSummary) => {
    if (summary.indexing_status === 'completed') {
      setActiveRepo(summary);
      setSelectedCitation(null);
      setActiveNav('dashboard');
    }
  };

  const handleSendMessage = async (question: string, overrideSearchMode?: SearchMode) => {
    if (!activeRepo || activeRepo.indexing_status !== 'completed') return;

    const targetRepoId = activeRepo.repo_id;
    if (inFlightReposRef.current.has(targetRepoId)) return;

    const activeMode = overrideSearchMode ?? searchMode;
    inFlightReposRef.current.add(targetRepoId);
    setLoadingByRepo((prev) => ({ ...prev, [targetRepoId]: true }));

    const userMsg: ChatMessage = {
      id: String(Date.now()),
      role: 'user',
      content: question,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setChatHistoryByRepo((prev) => ({
      ...prev,
      [targetRepoId]: [...(prev[targetRepoId] || []), userMsg],
    }));

    try {
      const data = await apiClient.sendChatMessage(targetRepoId, question, undefined, activeMode);
      if (!isMountedRef.current) return;

      const botMsg: ChatMessage = {
        id: String(Date.now() + 1),
        role: 'assistant',
        content: data.answer,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        citations: data.citations || [],
        retrievedCount: data.retrieved_chunks_count,
        distinctFilesCount:
          typeof data.distinct_files_count === 'number'
            ? data.distinct_files_count
            : new Set((data.citations || []).map((c) => c.file_path)).size,
        evidenceScope: data.evidence_scope,
        queryIntent: data.query_intent,
        retrievalPasses: data.retrieval_passes,
        searchMode: activeMode,
      };

      setChatHistoryByRepo((prev) => ({
        ...prev,
        [targetRepoId]: [...(prev[targetRepoId] || []), botMsg],
      }));
    } catch (err: any) {
      if (!isMountedRef.current) return;

      let errorMessage = 'Failed to generate answer from GroqCloud.';
      if (err instanceof ApiError) {
        errorMessage = err.message;
      } else if (err?.message) {
        errorMessage = err.message;
      }

      const errorMsg: ChatMessage = {
        id: String(Date.now() + 1),
        role: 'assistant',
        content: `Error: ${errorMessage}`,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        searchMode: activeMode,
        failedQuestion: question,
        isError: true,
      };
      setChatHistoryByRepo((prev) => ({
        ...prev,
        [targetRepoId]: [...(prev[targetRepoId] || []), errorMsg],
      }));
    } finally {
      inFlightReposRef.current.delete(targetRepoId);
      if (isMountedRef.current) {
        setLoadingByRepo((prev) => ({ ...prev, [targetRepoId]: false }));
      }
    }
  };

  const currentChatMessages = activeRepo ? chatHistoryByRepo[activeRepo.repo_id] || [] : [];
  const isChatLoading = Boolean(activeRepo && loadingByRepo[activeRepo.repo_id]);

  const handleSelectCitation = (citation: Citation) => {
    setSelectedCitation(citation);
    setActiveNav('explorer');
  };

  const handleLogout = () => {
    setForceResetScreen(false);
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
          setForceResetScreen(false);
          setResetToken('');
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
        backendHealthy={backendHealthy}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        user={user}
        onLogout={handleLogout}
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
              activeRepo={activeRepo}
              onNavigate={handleNavigateCoreTab}
              focusSection={activeNav === 'evaluation' ? 'evaluation' : 'overview'}
            />
          </div>

          <div style={{ display: activeCoreView === 'analyzer' ? 'block' : 'none' }}>
            <AnalyzerView
              activeRepo={activeRepo}
              onIngestSuccess={handleIngestSuccess}
            />
          </div>

          <div style={{ display: activeCoreView === 'chat' ? 'block' : 'none' }}>
            <ChatView
              activeRepo={activeRepo}
              messages={currentChatMessages}
              onSendMessage={handleSendMessage}
              isLoading={isChatLoading}
              searchMode={searchMode}
              onSearchModeChange={setSearchMode}
              onSelectCitation={handleSelectCitation}
            />
          </div>

          <div style={{ display: activeCoreView === 'explorer' ? 'block' : 'none' }}>
            <ExplorerView
              activeRepo={activeRepo}
              selectedCitation={selectedCitation}
              onSelectCitation={setSelectedCitation}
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
