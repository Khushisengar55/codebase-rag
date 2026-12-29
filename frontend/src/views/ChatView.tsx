import React, { useState, useRef, useEffect } from 'react';
import {
  Send,
  Sparkles,
  Bot,
  User,
  FileCode,
  Loader2,
  AlertCircle,
  RefreshCw,
  SlidersHorizontal,
  Plus,
  MessageSquare,
  Pencil,
  Trash2,
  Check,
  X,
} from 'lucide-react';
import {
  IngestionSummary,
  ChatMessage,
  ChatSession,
  Citation,
  SearchMode,
} from '../types';
import { MarkdownRenderer } from '../components/MarkdownRenderer';
import { formatShortTimestamp } from '../utils/workspace';

interface ChatViewProps {
  activeRepo: IngestionSummary | null;
  messages: ChatMessage[];
  onSendMessage: (question: string, overrideSearchMode?: SearchMode) => Promise<void>;
  onCancelRequest?: () => void;
  isLoading: boolean;
  searchMode: SearchMode;
  onSearchModeChange: (mode: SearchMode) => void;
  onSelectCitation: (citation: Citation) => void;
  sessions?: ChatSession[];
  activeSessionId?: string | null;
  isLoadingSessions?: boolean;
  sessionsError?: string | null;
  isLoadingMessages?: boolean;
  sessionActionError?: string | null;
  onCreateSession?: (title?: string) => Promise<void>;
  onSelectSession?: (sessionId: string) => Promise<void>;
  onRenameSession?: (sessionId: string, newTitle: string) => Promise<void>;
  onDeleteSession?: (sessionId: string) => Promise<void>;
  onRefreshSessions?: () => Promise<void>;
}

export const ChatView: React.FC<ChatViewProps> = ({
  activeRepo,
  messages,
  onSendMessage,
  onCancelRequest,
  isLoading,
  searchMode,
  onSearchModeChange,
  onSelectCitation,
  sessions = [],
  activeSessionId = null,
  isLoadingSessions = false,
  sessionsError = null,
  isLoadingMessages = false,
  sessionActionError = null,
  onCreateSession,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
  onRefreshSessions,
}) => {
  const [inputQuestion, setInputQuestion] = useState('');
  const [isCreatingSession, setIsCreatingSession] = useState(false);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [savingRenameId, setSavingRenameId] = useState<string | null>(null);
  const [confirmDeleteSessionId, setConfirmDeleteSessionId] = useState<string | null>(null);
  const [deletingSessionId, setDeletingSessionId] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setEditingSessionId(null);
    setEditingTitle('');
    setConfirmDeleteSessionId(null);
  }, [activeRepo?.repo_id]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading, activeSessionId]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputQuestion.trim();
    if (!trimmed || isLoading || isLoadingMessages || !activeRepo) return;

    setInputQuestion('');
    await onSendMessage(trimmed);
  };

  const handleCreateNewSession = async () => {
    if (!onCreateSession || isCreatingSession) return;
    setIsCreatingSession(true);
    try {
      await onCreateSession();
    } finally {
      setIsCreatingSession(false);
    }
  };

  const handleSaveRename = async (sessionId: string) => {
    if (!onRenameSession || savingRenameId) return;
    const trimmed = editingTitle.trim();
    if (!trimmed) return;
    setSavingRenameId(sessionId);
    try {
      await onRenameSession(sessionId, trimmed);
      setEditingSessionId(null);
      setEditingTitle('');
    } finally {
      setSavingRenameId(null);
    }
  };

  const handleConfirmDeleteSession = async (sessionId: string) => {
    if (!onDeleteSession || deletingSessionId) return;
    setDeletingSessionId(sessionId);
    try {
      await onDeleteSession(sessionId);
      setConfirmDeleteSessionId(null);
    } finally {
      setDeletingSessionId(null);
    }
  };

  const isIndexReady = activeRepo && activeRepo.indexing_status === 'completed';

  const contextBar = (
    <div
      className="card"
      style={{
        padding: '10px 16px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '10px',
      }}
    >
      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', minWidth: 0, overflowWrap: 'anywhere' }}>
        {activeRepo ? (
          <>
            Repository:{' '}
            <strong style={{ color: 'var(--accent-cyan)', fontFamily: 'var(--font-mono)' }}>
              {activeRepo.repo_url.replace('https://github.com/', '')}
            </strong>{' '}
            <span style={{ color: 'var(--text-muted)' }}>({activeRepo.repo_id})</span>
          </>
        ) : (
          'No active repository selected'
        )}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        <SlidersHorizontal size={13} color="var(--text-muted)" />
        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Retrieval:</span>
        {(['hybrid', 'semantic'] as SearchMode[]).map((mode) => (
          <button
            key={mode}
            type="button"
            onClick={() => onSearchModeChange(mode)}
            disabled={isLoading}
            className={`pill-toggle-btn ${searchMode === mode ? 'active' : ''}`}
          >
            {mode === 'hybrid' ? 'Hybrid (BM25 + Vector)' : 'Semantic Only'}
          </button>
        ))}
      </div>
    </div>
  );

  if (!activeRepo || !isIndexReady) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', height: 'calc(100vh - 140px)', gap: '16px' }}>
        {contextBar}
        <div
          className="card"
          style={{
            flex: 1,
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: '20px',
            padding: '24px',
            background: 'var(--bg-chat-stream)',
          }}
        >
          {!activeRepo ? (
            <div
              style={{
                margin: 'auto',
                textAlign: 'center',
                maxWidth: '440px',
                color: 'var(--text-muted)',
              }}
            >
              <AlertCircle size={36} color="var(--accent-amber)" style={{ margin: '0 auto 12px' }} />
              <h3 style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600 }}>
                No Active Repository Selected
              </h3>
              <p style={{ fontSize: '0.8125rem', marginTop: '6px' }}>
                Select a saved project from Dashboard or analyze a repository in Repository Analyzer before asking questions.
              </p>
            </div>
          ) : (
            <div
              style={{
                margin: 'auto',
                textAlign: 'center',
                maxWidth: '440px',
                color: 'var(--text-muted)',
              }}
            >
              <AlertCircle size={36} color="var(--accent-rose)" style={{ margin: '0 auto 12px' }} />
              <h3 style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600 }}>
                Repository Not Fully Indexed
              </h3>
              <p style={{ fontSize: '0.8125rem', marginTop: '6px' }}>
                Indexing status is currently <strong>{activeRepo.indexing_status}</strong>. Chat is enabled only when indexing completes successfully.
              </p>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="chat-workspace-shell">
      {/* Persistent Chat Sessions Sidebar/Panel */}
      <aside className="card chat-sessions-panel" aria-label="Conversation history">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '7px', fontWeight: 700, fontSize: '0.84rem', color: 'var(--text-primary)' }}>
            <MessageSquare size={15} color="var(--accent-cyan)" />
            <span>Conversations</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            {onRefreshSessions && (
              <button
                type="button"
                className="sidebar-icon-btn"
                onClick={() => void onRefreshSessions()}
                disabled={isLoadingSessions}
                aria-label="Refresh chat sessions"
                title="Refresh chat sessions"
              >
                <RefreshCw size={13} className={isLoadingSessions ? 'animate-spin' : ''} />
              </button>
            )}
            {onCreateSession && (
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleCreateNewSession()}
                disabled={isCreatingSession}
                style={{ padding: '5px 10px', fontSize: '0.74rem' }}
              >
                {isCreatingSession ? <Loader2 size={13} className="animate-spin" /> : <Plus size={13} />}
                New Chat
              </button>
            )}
          </div>
        </div>

        {(sessionsError || sessionActionError) && (
          <div className="alert-banner danger" style={{ padding: '8px 10px', fontSize: '0.74rem' }}>
            <AlertCircle size={14} />
            <div>{sessionActionError || sessionsError}</div>
          </div>
        )}

        <div className="chat-sessions-list">
          {isLoadingSessions && sessions.length === 0 ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--text-muted)', fontSize: '0.78rem', padding: '10px 4px' }}>
              <Loader2 size={14} className="animate-spin" />
              Loading conversations...
            </div>
          ) : sessions.length === 0 ? (
            <div style={{ color: 'var(--text-muted)', fontSize: '0.76rem', lineHeight: 1.45, padding: '8px 4px' }}>
              No saved conversations for this project yet. Ask a question or click <strong>New Chat</strong> to create one.
            </div>
          ) : (
            sessions.map((session) => {
              const isSelected = activeSessionId === session.id;
              const isEditing = editingSessionId === session.id;
              const isConfirmingDelete = confirmDeleteSessionId === session.id;
              const isSaving = savingRenameId === session.id;
              const isDeleting = deletingSessionId === session.id;

              return (
                <div
                  key={session.id}
                  className={`chat-session-item ${isSelected ? 'active' : ''}`}
                >
                  {isEditing ? (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <input
                        type="text"
                        className="input-field"
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            void handleSaveRename(session.id);
                          } else if (e.key === 'Escape') {
                            setEditingSessionId(null);
                            setEditingTitle('');
                          }
                        }}
                        disabled={isSaving}
                        maxLength={255}
                        aria-label="Session title"
                        style={{ padding: '5px 8px', fontSize: '0.76rem', flex: 1 }}
                      />
                      <button
                        type="button"
                        className="sidebar-icon-btn"
                        onClick={() => void handleSaveRename(session.id)}
                        disabled={isSaving || !editingTitle.trim()}
                        aria-label="Save title"
                        title="Save title"
                      >
                        {isSaving ? <Loader2 size={13} className="animate-spin" /> : <Check size={13} />}
                      </button>
                      <button
                        type="button"
                        className="sidebar-icon-btn"
                        onClick={() => {
                          setEditingSessionId(null);
                          setEditingTitle('');
                        }}
                        disabled={isSaving}
                        aria-label="Cancel rename"
                        title="Cancel rename"
                      >
                        <X size={13} />
                      </button>
                    </div>
                  ) : (
                    <>
                      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '6px' }}>
                        <button
                          type="button"
                          className="chat-session-select-btn"
                          onClick={() => {
                            if (!isSelected && onSelectSession) {
                              void onSelectSession(session.id);
                            }
                          }}
                        >
                          <div className="chat-session-title" title={session.title}>
                            {session.title}
                          </div>
                          {session.last_message_preview && (
                            <div className="chat-session-preview" title={session.last_message_preview}>
                              {session.last_message_preview}
                            </div>
                          )}
                        </button>

                        <div style={{ display: 'flex', alignItems: 'center', gap: '2px', flexShrink: 0 }}>
                          {onRenameSession && (
                            <button
                              type="button"
                              className="sidebar-icon-btn"
                              onClick={() => {
                                setConfirmDeleteSessionId(null);
                                setEditingSessionId(session.id);
                                setEditingTitle(session.title);
                              }}
                              aria-label={`Rename ${session.title}`}
                              title="Rename conversation"
                            >
                              <Pencil size={12} />
                            </button>
                          )}
                          {onDeleteSession && !isConfirmingDelete && (
                            <button
                              type="button"
                              className="sidebar-icon-btn"
                              onClick={() => {
                                setEditingSessionId(null);
                                setConfirmDeleteSessionId(session.id);
                              }}
                              aria-label={`Delete ${session.title}`}
                              title="Delete conversation"
                            >
                              <Trash2 size={12} color="var(--accent-rose)" />
                            </button>
                          )}
                        </div>
                      </div>

                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '6px', fontSize: '0.67rem', color: 'var(--text-muted)' }}>
                        <span>{session.message_count} msgs</span>
                        <span>{formatShortTimestamp(session.updated_at)}</span>
                      </div>

                      {isConfirmingDelete && (
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '6px', paddingTop: '4px', borderTop: '1px solid var(--border-subtle)' }}>
                          <span style={{ fontSize: '0.7rem', color: 'var(--accent-rose)' }}>Delete chat?</span>
                          <div style={{ display: 'flex', gap: '4px' }}>
                            <button
                              type="button"
                              className="btn btn-secondary"
                              style={{ padding: '3px 8px', fontSize: '0.68rem', color: 'var(--accent-rose)', borderColor: 'var(--accent-rose)' }}
                              disabled={isDeleting}
                              onClick={() => void handleConfirmDeleteSession(session.id)}
                            >
                              {isDeleting ? '...' : 'Confirm'}
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary"
                              style={{ padding: '3px 8px', fontSize: '0.68rem' }}
                              disabled={isDeleting}
                              onClick={() => setConfirmDeleteSessionId(null)}
                            >
                              Cancel
                            </button>
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Chat Conversation Column */}
      <div className="chat-main-column">
        {contextBar}

        {/* Chat Messages Container */}
        <div
          className="card"
          style={{
            flex: 1,
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: '20px',
            padding: '24px',
            background: 'var(--bg-chat-stream)',
          }}
        >
          {isLoadingMessages ? (
            <div style={{ margin: 'auto', display: 'flex', alignItems: 'center', gap: '10px', color: 'var(--text-secondary)', fontSize: '0.86rem' }}>
              <Loader2 size={18} className="animate-spin" color="var(--accent-cyan)" />
              Restoring conversation history...
            </div>
          ) : messages.length === 0 ? (
          <div
            style={{
              margin: 'auto',
              textAlign: 'center',
              maxWidth: '480px',
              color: 'var(--text-muted)',
            }}
          >
            <Sparkles size={36} color="var(--accent-cyan)" style={{ margin: '0 auto 12px' }} />
            <h3 style={{ color: 'var(--text-primary)', fontSize: '1.125rem', fontWeight: 600 }}>
              Ask Anything About the Codebase
            </h3>
            <p style={{ fontSize: '0.8125rem', marginTop: '6px' }}>
              Questions are answered using semantic retrieval, AST chunk context, and verified source citations.
            </p>
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
                marginTop: '20px',
                textAlign: 'left',
              }}
            >
              {[
                'What is the complete project about and how is it structured?',
                'How do the frontend and backend communicate?',
                'How does CORS, security, or ingestion pipeline work?',
              ].map((example) => (
                <button
                  key={example}
                  type="button"
                  onClick={() => setInputQuestion(example)}
                  className="explorer-node-btn"
                  style={{
                    justifyContent: 'flex-start',
                    padding: '9px 12px',
                    color: 'var(--text-secondary)',
                    fontSize: '0.75rem',
                  }}
                >
                  💡 "{example}"
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              style={{
                display: 'flex',
                gap: '14px',
                alignItems: 'flex-start',
                flexDirection: msg.role === 'user' ? 'row-reverse' : 'row',
              }}
            >
              <div
                style={{
                  width: '32px',
                  height: '32px',
                  borderRadius: '50%',
                  background: msg.role === 'user' ? 'var(--bg-user-bubble)' : msg.isError ? 'var(--accent-rose)' : 'var(--bg-glass-strong)',
                  border: msg.role === 'assistant' ? '1px solid var(--border-subtle)' : 'none',
                  boxShadow: msg.role === 'user' ? 'var(--glow-cyan)' : 'var(--shadow-sm)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  flexShrink: 0,
                }}
              >
                {msg.role === 'user' ? (
                  <User size={16} color="#fff" />
                ) : (
                  <Bot size={16} color={msg.isError ? '#fff' : 'var(--accent-cyan)'} />
                )}
              </div>

              <div
                style={{
                  maxWidth: '82%',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '8px',
                  alignItems: msg.role === 'user' ? 'flex-end' : 'flex-start',
                }}
              >
                <div
                  style={{
                    background: msg.role === 'user' ? 'var(--bg-user-bubble)' : msg.isError ? 'var(--accent-rose-soft)' : 'var(--bg-glass-strong)',
                    border: msg.role === 'user' ? 'none' : msg.isError ? '1px solid var(--border-rose)' : '1px solid var(--border-default)',
                    boxShadow: msg.role === 'user' ? 'var(--glow-cyan)' : 'var(--shadow-sm)',
                    padding: '12px 18px',
                    borderRadius: '12px',
                    color: msg.role === 'user' ? '#fff' : msg.isError ? 'var(--accent-rose)' : 'var(--text-primary)',
                    fontSize: '0.875rem',
                    lineHeight: '1.6',
                    width: '100%',
                  }}
                >
                  {msg.role === 'user' ? (
                    <div style={{ whiteSpace: 'pre-wrap' }}>{msg.content}</div>
                  ) : msg.isError ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                      <div style={{ whiteSpace: 'pre-wrap' }}>{msg.content}</div>
                      {msg.failedQuestion && isIndexReady && !isLoading && (
                        <div>
                          <button
                            type="button"
                            onClick={() => void onSendMessage(msg.failedQuestion!, msg.searchMode)}
                            className="btn btn-secondary"
                            style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                          >
                            <RefreshCw size={12} />
                            Retry
                          </button>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div>
                      {(() => {
                        const fileCount =
                          typeof msg.distinctFilesCount === 'number'
                            ? msg.distinctFilesCount
                            : new Set((msg.citations || []).map((c) => c.file_path)).size;
                        const scopeLabel =
                          msg.evidenceScope === 'project_level'
                            ? 'Project-Level Evidence'
                            : msg.evidenceScope === 'insufficient'
                            ? 'Insufficient Evidence'
                            : 'Partial Evidence';
                        const scopeColor =
                          msg.evidenceScope === 'project_level'
                            ? 'var(--accent-emerald)'
                            : msg.evidenceScope === 'insufficient'
                            ? 'var(--accent-rose)'
                            : 'var(--accent-amber)';
                        return (
                          <div
                            style={{
                              fontSize: '0.7rem',
                              color: 'var(--text-muted)',
                              marginBottom: '8px',
                              paddingBottom: '6px',
                              borderBottom: '1px solid var(--border-subtle)',
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              flexWrap: 'wrap',
                              gap: '6px',
                            }}
                          >
                            <span>
                              Generated Explanation •{' '}
                              {msg.searchMode === 'semantic' ? 'Semantic Search' : 'Hybrid Search'}
                            </span>
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                              <span>
                                {msg.retrievedCount ?? 0}{' '}
                                {(msg.retrievedCount ?? 0) === 1 ? 'chunk' : 'chunks'} across{' '}
                                {fileCount} {fileCount === 1 ? 'file' : 'files'}
                              </span>
                              <span
                                style={{
                                  color: scopeColor,
                                  fontWeight: 600,
                                }}
                              >
                                • {scopeLabel}
                              </span>
                            </span>
                          </div>
                        );
                      })()}
                      <MarkdownRenderer
                        content={msg.content}
                        citations={msg.citations}
                        onSelectCitation={onSelectCitation}
                      />
                    </div>
                  )}
                </div>

                {/* Empty / Uncited Evidence Notice */}
                {msg.role === 'assistant' &&
                  !msg.isError &&
                  (!msg.citations || msg.citations.length === 0) && (
                    <div
                      style={{
                        fontSize: '0.75rem',
                        color: 'var(--text-muted)',
                        background: 'var(--bg-tertiary)',
                        border: '1px solid var(--border-subtle)',
                        borderRadius: '6px',
                        padding: '6px 10px',
                        width: '100%',
                      }}
                    >
                      {(msg.retrievedCount ?? 0) === 0
                        ? 'No matching repository code chunks were retrieved for this query.'
                        : 'No verified source citations were attached to this response.'}
                    </div>
                  )}

                {/* Grounded Citations Display */}
                {msg.citations && msg.citations.length > 0 && (
                  <div
                    style={{
                      background: 'var(--bg-tertiary)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '8px',
                      padding: '10px 14px',
                      width: '100%',
                    }}
                  >
                    <div
                      style={{
                        fontSize: '0.75rem',
                        fontWeight: 600,
                        color: 'var(--text-muted)',
                        textTransform: 'uppercase',
                        letterSpacing: '0.05em',
                        marginBottom: '6px',
                        display: 'flex',
                        alignItems: 'center',
                        gap: '6px',
                      }}
                    >
                      <FileCode size={12} color="var(--accent-cyan)" />
                      Retrieved Source Evidence ({msg.citations.length})
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                      {msg.citations.map((c, idx) => (
                        <div
                          key={c.chunk_id || idx}
                          onClick={() => onSelectCitation(c)}
                          className="citation-card"
                        >
                          <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>
                            [{c.citation_id || idx + 1}] {c.file_path}
                            {c.start_line > 0 && c.end_line >= c.start_line
                              ? `:${c.start_line}-${c.end_line}`
                              : ''}
                          </span>
                          <span style={{ color: 'var(--text-muted)' }}>
                            {c.symbol_name ? `(${c.symbol_name})` : c.symbol_type}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
                  {msg.timestamp}
                </span>
              </div>
            </div>
          ))
        )}

        {isLoading && (
          <div style={{ display: 'flex', gap: '14px', alignItems: 'center' }}>
            <div
              style={{
                width: '32px',
                height: '32px',
                borderRadius: '50%',
                background: 'var(--bg-tertiary)',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Bot size={16} color="var(--accent-cyan)" />
            </div>
            <div
              style={{
                background: 'var(--bg-card)',
                border: '1px solid var(--border-subtle)',
                padding: '10px 16px',
                borderRadius: '10px',
                display: 'flex',
                alignItems: 'center',
                gap: '10px',
                color: 'var(--text-secondary)',
                fontSize: '0.8125rem',
              }}
            >
              <Loader2 size={16} className="animate-spin" />
              <span>Retrieving context & generating answer...</span>
              {onCancelRequest && (
                <button
                  type="button"
                  onClick={onCancelRequest}
                  className="btn btn-secondary"
                  style={{ padding: '3px 9px', fontSize: '0.72rem' }}
                >
                  Cancel
                </button>
              )}
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Input Box */}
      <form onSubmit={handleSubmit} style={{ display: 'flex', gap: '12px' }}>
        <input
          type="text"
          className="input-field"
          placeholder={
            !activeRepo
              ? 'Analyze a repository first'
              : !isIndexReady
                ? 'Waiting for indexing to complete...'
                : `Ask a question about ${activeRepo.repo_url.split('/').pop()}...`
          }
          value={inputQuestion}
          onChange={(e) => setInputQuestion(e.target.value)}
          disabled={!isIndexReady || isLoading || isLoadingMessages}
          style={{ flex: 1 }}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={!isIndexReady || !inputQuestion.trim() || isLoading || isLoadingMessages}
        >
          <Send size={16} />
          Send
        </button>
      </form>
      </div>
    </div>
  );
};
