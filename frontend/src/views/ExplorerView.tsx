import React from 'react';
import {
  FolderTree,
  Tag,
  Code2,
  AlertCircle,
} from 'lucide-react';
import { IngestionSummary, Citation } from '../types';

interface ExplorerViewProps {
  activeRepo: IngestionSummary | null;
  selectedCitation: Citation | null;
}

export const ExplorerView: React.FC<ExplorerViewProps> = ({
  activeRepo,
  selectedCitation,
}) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <FolderTree size={18} color="var(--accent-cyan)" />
              Source Code & Grounded Citation Explorer
            </div>
            <div className="card-desc">
              {activeRepo ? `Active Repository: ${activeRepo.repo_url}` : 'Inspect verified source code citations and line-referenced snippets.'}
            </div>
          </div>
        </div>

        {/* Selected Citation Focus */}
        {selectedCitation ? (
          <div
            style={{
              background: 'rgba(6, 182, 212, 0.08)',
              border: '1px solid rgba(6, 182, 212, 0.3)',
              borderRadius: '8px',
              padding: '16px',
              marginBottom: '20px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Tag size={16} color="var(--accent-cyan)" />
                <span style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Grounded Citation Focus:
                </span>
                <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)', fontSize: '0.875rem' }}>
                  {selectedCitation.file_path}
                </span>
              </div>
              <span className="badge badge-info">
                Lines {selectedCitation.start_line} - {selectedCitation.end_line}
              </span>
            </div>

            <div style={{ marginTop: '8px', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
              Symbol: <strong>{selectedCitation.symbol_name || 'N/A'}</strong> ({selectedCitation.symbol_type}) • Chunk ID: {selectedCitation.chunk_id}
            </div>
          </div>
        ) : (
          <div
            style={{
              background: 'var(--bg-tertiary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              padding: '16px',
              marginBottom: '20px',
              display: 'flex',
              alignItems: 'center',
              gap: '12px',
              color: 'var(--text-secondary)',
              fontSize: '0.8125rem',
            }}
          >
            <AlertCircle size={18} color="var(--accent-cyan)" />
            <span>
              Select any grounded citation in the AI Chat to jump directly to its verified source lines and code snippet.
            </span>
          </div>
        )}

        {/* Source Code Viewer Layout */}
        <div
          style={{
            background: '#070a12',
            border: '1px solid var(--border-subtle)',
            borderRadius: '8px',
            display: 'flex',
            flexDirection: 'column',
            minHeight: '380px',
          }}
        >
          <div
            style={{
              height: '42px',
              borderBottom: '1px solid var(--border-subtle)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '0 16px',
              fontSize: '0.75rem',
              color: 'var(--text-muted)',
              fontFamily: 'var(--font-mono)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Code2 size={14} color="var(--accent-cyan)" />
              <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
                {selectedCitation ? selectedCitation.file_path : 'Citation Source Viewer'}
              </span>
            </div>
            <span>
              {selectedCitation ? `Lines ${selectedCitation.start_line}–${selectedCitation.end_line}` : 'Awaiting citation selection'}
            </span>
          </div>

          <div
            className="code-block"
            style={{
              flex: 1,
              border: 'none',
              borderRadius: 0,
              margin: 0,
              display: 'flex',
              gap: '16px',
              padding: '16px',
            }}
          >
            {selectedCitation ? (
              <>
                {/* Line Numbers */}
                <div
                  style={{
                    color: 'var(--text-muted)',
                    textAlign: 'right',
                    userSelect: 'none',
                    borderRight: '1px solid var(--border-subtle)',
                    paddingRight: '12px',
                  }}
                >
                  {Array.from({
                    length: Math.max(1, selectedCitation.end_line - selectedCitation.start_line + 1),
                  }).map((_, i) => (
                    <div key={i + selectedCitation.start_line}>
                      {i + selectedCitation.start_line}
                    </div>
                  ))}
                </div>

                {/* Actual Grounded Snippet from Backend Citation */}
                <div style={{ flex: 1, color: '#e2e8f0', overflowX: 'auto' }}>
                  <pre style={{ margin: 0, fontFamily: 'inherit' }}>
                    {selectedCitation.snippet || '(Snippet content not provided)'}
                  </pre>
                </div>
              </>
            ) : (
              <div
                style={{
                  margin: 'auto',
                  textAlign: 'center',
                  color: 'var(--text-muted)',
                  fontSize: '0.8125rem',
                }}
              >
                No citation selected. When you ask questions in the AI Chat, clicking any citation reference will display the exact retrieved source code here.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
