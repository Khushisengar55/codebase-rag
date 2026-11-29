import React, { useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { Header } from './components/Header';
import { DashboardView } from './views/DashboardView';
import { AnalyzerView } from './views/AnalyzerView';
import { ChatView } from './views/ChatView';
import { ExplorerView } from './views/ExplorerView';
import { NavTab, IngestionSummary, ChatMessage, Citation } from './types';
import { apiClient, ApiError } from './api/client';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [activeRepo, setActiveRepo] = useState<IngestionSummary | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [isChatLoading, setIsChatLoading] = useState(false);
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const handleIngestSuccess = (summary: IngestionSummary) => {
    if (summary.indexing_status === 'completed') {
      setActiveRepo(summary);
      setActiveTab('dashboard');
    }
  };

  const handleSendMessage = async (question: string) => {
    if (!activeRepo) return;

    const userMsg: ChatMessage = {
      id: String(Date.now()),
      role: 'user',
      content: question,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    setChatMessages((prev) => [...prev, userMsg]);
    setIsChatLoading(true);

    try {
      const data = await apiClient.sendChatMessage(activeRepo.repo_id, question, 5);
      const botMsg: ChatMessage = {
        id: String(Date.now() + 1),
        role: 'assistant',
        content: data.answer,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        citations: data.citations || [],
        retrievedCount: data.retrieved_chunks_count,
      };

      setChatMessages((prev) => [...prev, botMsg]);
    } catch (err: any) {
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
        isError: true,
      };
      setChatMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsChatLoading(false);
    }
  };

  const handleSelectCitation = (citation: Citation) => {
    setSelectedCitation(citation);
    setActiveTab('explorer');
  };

  return (
    <div className="app-container">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        activeRepo={activeRepo}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <div className="main-wrapper">
        <Header
          activeTab={activeTab}
          activeRepo={activeRepo}
          onToggleMobile={() => setMobileSidebarOpen((prev) => !prev)}
        />

        <main className="content-body">
          {activeTab === 'dashboard' && (
            <DashboardView
              activeRepo={activeRepo}
              onNavigate={setActiveTab}
            />
          )}

          {activeTab === 'analyzer' && (
            <AnalyzerView
              activeRepo={activeRepo}
              onIngestSuccess={handleIngestSuccess}
            />
          )}

          {activeTab === 'chat' && (
            <ChatView
              activeRepo={activeRepo}
              messages={chatMessages}
              onSendMessage={handleSendMessage}
              isLoading={isChatLoading}
              onSelectCitation={handleSelectCitation}
            />
          )}

          {activeTab === 'explorer' && (
            <ExplorerView
              activeRepo={activeRepo}
              selectedCitation={selectedCitation}
            />
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
