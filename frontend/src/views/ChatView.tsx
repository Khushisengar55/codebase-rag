import React, { useState, useRef, useEffect } from 'react';
import {
  Send,
  Sparkles,
  Bot,
  User,
  FileCode,
  Loader2,
  AlertCircle,
} from 'lucide-react';
import { IngestionSummary, ChatMessage, Citation } from '../types';
import { MarkdownRenderer } from '../components/MarkdownRenderer';

interface ChatViewProps {
  activeRepo: IngestionSummary | null;
  messages: ChatMessage[];
  onSendMessage: (question: string) => Promise<void>;
  isLoading: boolean;
  onSelectCitation: (citation: Citation) => void;
}

export const ChatView: React.FC<ChatViewProps> = ({
  activeRepo,
  messages,
  onSendMessage,
  isLoading,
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
          background: 'var(--bg-secondary)',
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
              Please analyze a GitHub repository in the Repository Analyzer before asking questions.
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
                'How is CORS configured for the frontend?',
                'Where is the repository ingestion logic implemented?',
                'How does AST function and class chunking work?',
              ].map((example) => (
                <button
                  key={example}
                  onClick={() => setInputQuestion(example)}
                  style={{
                    background: 'var(--bg-tertiary)',
                    border: '1px solid var(--border-subtle)',
                    padding: '8px 12px',
                    borderRadius: '6px',
                    color: 'var(--text-secondary)',
                    fontSize: '0.75rem',
                    cursor: 'pointer',
                    textAlign: 'left',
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
                  background: msg.role === 'user' ? 'var(--accent-blue)' : msg.isError ? 'var(--accent-rose)' : 'var(--bg-tertiary)',
                  border: msg.role === 'assistant' ? '1px solid var(--border-subtle)' : 'none',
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
                    background: msg.role === 'user' ? 'var(--accent-blue)' : msg.isError ? 'rgba(244, 63, 94, 0.1)' : 'var(--bg-card)',
                    border: msg.role === 'user' ? 'none' : msg.isError ? '1px solid rgba(244, 63, 94, 0.3)' : '1px solid var(--border-subtle)',
                    padding: '12px 18px',
                    borderRadius: '10px',
                    color: msg.role === 'user' ? '#fff' : msg.isError ? 'var(--accent-rose)' : 'var(--text-primary)',
                    fontSize: '0.875rem',
                    lineHeight: '1.6',
                    width: '100%',
                  }}
                >
                  {msg.role === 'user' ? (
                    <div style={{ whiteSpace: 'pre-wrap' }}>{msg.content}</div>
                  ) : msg.isError ? (
                    <div style={{ whiteSpace: 'pre-wrap' }}>{msg.content}</div>
                  ) : (
                    <MarkdownRenderer
                      content={msg.content}
                      citations={msg.citations}
                      onSelectCitation={onSelectCitation}
                    />
                  )}
                </div>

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
                      Grounded Source Citations ({msg.citations.length})
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                      {msg.citations.map((c, idx) => (
                        <div
                          key={c.chunk_id || idx}
                          onClick={() => onSelectCitation(c)}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            padding: '6px 10px',
                            background: 'var(--bg-input)',
                            border: '1px solid var(--border-subtle)',
                            borderRadius: '6px',
                            fontSize: '0.75rem',
                            cursor: 'pointer',
                            transition: 'border-color 0.15s ease',
                          }}
                        >
                          <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>
                            [{c.citation_id || idx + 1}] {c.file_path}:{c.start_line}-{c.end_line}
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
