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
} from 'lucide-react';
import { IngestionSummary, ChatMessage, Citation, SearchMode } from '../types';
import { MarkdownRenderer } from '../components/MarkdownRenderer';

interface ChatViewProps {
  activeRepo: IngestionSummary | null;
  messages: ChatMessage[];
  onSendMessage: (question: string, overrideSearchMode?: SearchMode) => Promise<void>;
  isLoading: boolean;
  searchMode: SearchMode;
  onSearchModeChange: (mode: SearchMode) => void;
  onSelectCitation: (citation: Citation) => void;
}

export const ChatView: React.FC<ChatViewProps> = ({
  activeRepo,
  messages,
  onSendMessage,
  isLoading,
  searchMode,
  onSearchModeChange,
  onSelectCitation,
}) => {
  const [inputQuestion, setInputQuestion] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputQuestion.trim();
    if (!trimmed || isLoading || !activeRepo) return;

    setInputQuestion('');
    await onSendMessage(trimmed);
  };

  const isIndexReady = activeRepo && activeRepo.indexing_status === 'completed';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: 'calc(100vh - 140px)', gap: '16px' }}>
      {/* Repository Context & Search Mode Bar */}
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
        <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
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
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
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
              Please analyze a GitHub repository or upload a local project folder in the Repository Analyzer before asking questions.
            </p>
          </div>
        ) : !isIndexReady ? (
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
                gap: '8px',
                color: 'var(--text-secondary)',
                fontSize: '0.8125rem',
              }}
            >
              <Loader2 size={16} className="animate-spin" />
              Retrieving context & generating answer...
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
          disabled={!isIndexReady || isLoading}
          style={{ flex: 1 }}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={!isIndexReady || !inputQuestion.trim() || isLoading}
        >
          <Send size={16} />
          Send
        </button>
      </form>
    </div>
  );
};
