import React, { useState } from 'react';
import { Copy, Check, FileCode } from 'lucide-react';
import { Citation } from '../types';

interface MarkdownRendererProps {
  content: string;
  citations?: Citation[];
  onSelectCitation?: (citation: Citation) => void;
}

// ---------------------------------------------------------------------------
// Syntax Highlighter for Code Blocks (Zero-dependency, XSS-safe React Spans)
// ---------------------------------------------------------------------------

const PYTHON_KEYWORDS = new Set([
  'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue',
  'def', 'del', 'elif', 'else', 'except', 'finally', 'for', 'from',
  'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not',
  'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
  'True', 'False', 'None', 'self',
]);

const JS_KEYWORDS = new Set([
  'break', 'case', 'catch', 'class', 'const', 'continue', 'debugger',
  'default', 'delete', 'do', 'else', 'export', 'extends', 'finally',
  'for', 'function', 'if', 'import', 'in', 'instanceof', 'let', 'new',
  'return', 'super', 'switch', 'this', 'throw', 'try', 'typeof', 'var',
  'void', 'while', 'with', 'yield', 'async', 'await', 'interface', 'type',
  'null', 'undefined', 'true', 'false',
]);

export function highlightCodeLine(line: string, lang: string): React.ReactNode[] {
  const normLang = (lang || '').toLowerCase().trim();
  const nodes: React.ReactNode[] = [];

  // JSON syntax highlighting
  if (normLang === 'json') {
    let cursor = 0;
    const jsonRegex = /("(?:\\.|[^"\\])*"(?:\s*:)?)|(\b-?\d+(?:\.\d+)?\b)|(\btrue\b|\bfalse\b|\bnull\b)|([{}[\],:])/g;
    let match: RegExpExecArray | null;

    while ((match = jsonRegex.exec(line)) !== null) {
      if (match.index > cursor) {
        nodes.push(line.slice(cursor, match.index));
      }
      const token = match[0];
      if (token.endsWith(':')) {
        // JSON Key
        const keyText = token.slice(0, -1);
        nodes.push(
          <span key={match.index} style={{ color: '#38bdf8', fontWeight: 600 }}>
            {keyText}
          </span>
        );
        nodes.push(':');
      } else if (token.startsWith('"')) {
        // JSON String
        nodes.push(
          <span key={match.index} style={{ color: '#34d399' }}>
            {token}
          </span>
        );
      } else if (match[2]) {
        // Number
        nodes.push(
          <span key={match.index} style={{ color: '#fbbf24' }}>
            {token}
          </span>
        );
      } else if (match[3]) {
        // Boolean or null
        nodes.push(
          <span key={match.index} style={{ color: '#c084fc', fontWeight: 600 }}>
            {token}
          </span>
        );
      } else {
        nodes.push(token);
      }
      cursor = jsonRegex.lastIndex;
    }
    if (cursor < line.length) {
      nodes.push(line.slice(cursor));
    }
    return nodes.length > 0 ? nodes : [line];
  }

  // Python / JS / TS / Generic highlighting
  const keywords = normLang.includes('py') ? PYTHON_KEYWORDS : JS_KEYWORDS;
  let cursor = 0;
  // Tokens: comments, strings, words/identifiers, numbers, decorators
  const codeRegex = /(#.*$|\/\/.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(\b[A-Za-z_]\w*\b)|(\b\d+(?:\.\d+)?\b)|(@\w+)/g;
  let match: RegExpExecArray | null;

  while ((match = codeRegex.exec(line)) !== null) {
    if (match.index > cursor) {
      nodes.push(line.slice(cursor, match.index));
    }
    const token = match[0];
    if (match[1]) {
      // Comment
      nodes.push(
        <span key={match.index} style={{ color: '#64748b', fontStyle: 'italic' }}>
          {token}
        </span>
      );
    } else if (match[2]) {
      // String
      nodes.push(
        <span key={match.index} style={{ color: '#34d399' }}>
          {token}
        </span>
      );
    } else if (match[3]) {
      // Identifier or Keyword
      if (keywords.has(token)) {
        nodes.push(
          <span key={match.index} style={{ color: '#60a5fa', fontWeight: 600 }}>
            {token}
          </span>
        );
      } else {
        nodes.push(token);
      }
    } else if (match[4]) {
      // Number
      nodes.push(
        <span key={match.index} style={{ color: '#fbbf24' }}>
          {token}
        </span>
      );
    } else if (match[5]) {
      // Decorator
      nodes.push(
        <span key={match.index} style={{ color: '#22d3ee', fontWeight: 500 }}>
          {token}
        </span>
      );
    } else {
      nodes.push(token);
    }
    cursor = codeRegex.lastIndex;
  }
  if (cursor < line.length) {
    nodes.push(line.slice(cursor));
  }
  return nodes.length > 0 ? nodes : [line];
}

// ---------------------------------------------------------------------------
// Code Block Component with Copy-to-Clipboard & Horizontal Scroll
// ---------------------------------------------------------------------------

const CodeBlock: React.FC<{ code: string; language: string }> = ({ code, language }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback
    }
  };

  const lines = code.split('\n');

  return (
    <div
      style={{
        margin: '12px 0',
        borderRadius: '8px',
        overflow: 'hidden',
        border: '1px solid var(--border-subtle)',
        background: '#090d16',
        fontSize: '0.8125rem',
        boxShadow: 'var(--shadow-sm)',
        maxWidth: '100%',
      }}
    >
      {/* Code Header Bar */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '6px 12px',
          background: 'var(--bg-tertiary)',
          borderBottom: '1px solid var(--border-subtle)',
          color: 'var(--text-muted)',
          fontSize: '0.7rem',
          fontWeight: 600,
          textTransform: 'uppercase',
          letterSpacing: '0.05em',
        }}
      >
        <span>{language || 'code'}</span>
        <button
          type="button"
          onClick={handleCopy}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '4px',
            background: 'transparent',
            border: 'none',
            color: copied ? 'var(--accent-emerald)' : 'var(--text-secondary)',
            fontSize: '0.7rem',
            cursor: 'pointer',
            padding: '2px 6px',
            borderRadius: '4px',
            transition: 'color 0.15s ease',
          }}
          title="Copy code"
        >
          {copied ? (
            <>
              <Check size={12} color="var(--accent-emerald)" />
              <span>Copied!</span>
            </>
          ) : (
            <>
              <Copy size={12} />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>

      {/* Code Content */}
      <pre
        style={{
          margin: 0,
          padding: '12px 16px',
          overflowX: 'auto',
          maxWidth: '100%',
          fontFamily: 'var(--font-mono)',
          lineHeight: '1.5',
          color: '#e2e8f0',
          whiteSpace: 'pre',
          wordBreak: 'normal',
        }}
      >
        <code>
          {lines.map((line, idx) => (
            <div key={idx} style={{ minHeight: '1.25em' }}>
              {highlightCodeLine(line, language)}
            </div>
          ))}
        </code>
      </pre>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Inline Markdown Parser (Bold, Italic, Strikethrough, Code, Citations, Links)
// ---------------------------------------------------------------------------

export function renderInlineMarkdown(
  text: string,
  citations?: Citation[],
  onSelectCitation?: (citation: Citation) => void
): React.ReactNode[] {
  if (!text) return [];

  // Tokenize citation markers, inline code, bold-italic, bold, italic, strikethrough, links
  // Pattern components:
  // 1: Citation marker: [Source 1] or [Source 12] or [1] (bounded)
  // 2: Inline code: `...`
  // 3: Bold+Italic: ***...*** or ___...___
  // 4: Bold: **...** or __...__
  // 5: Strikethrough: ~~...~~
  // 6: Italic: *...* or _..._
  // 7: Link: [text](url)
  const inlineRegex = /(\[(?:Source\s+)?(\d+)\])|(`([^`]+)`)|(\*\*\*([^*]+)\*\*\*|___([^_]+)___)|(\*\*([^*]+)\*\*|__([^_]+)__)|(~~([^~]+)~~)|(\*([^*]+)\*|_([^_]+)_)|(\[([^\]]+)\]\((https?:\/\/[^\s)]+)\))/g;

  const result: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = inlineRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      result.push(text.slice(lastIndex, match.index));
    }

    if (match[1]) {
      // Citation marker: [Source X] or [X]
      const citNum = parseInt(match[2], 10);
      const matchedCitation = citations?.find(
        (c, idx) => (c.citation_id === citNum) || (idx + 1 === citNum)
      );

      if (matchedCitation && onSelectCitation) {
        result.push(
          <button
            key={`cit-${match.index}`}
            type="button"
            onClick={() => onSelectCitation(matchedCitation)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '4px',
              background: 'rgba(6, 182, 212, 0.12)',
              border: '1px solid rgba(6, 182, 212, 0.35)',
              borderRadius: '4px',
              padding: '1px 6px',
              margin: '0 3px',
              color: 'var(--accent-cyan)',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.75rem',
              fontWeight: 600,
              cursor: 'pointer',
              verticalAlign: 'baseline',
              transition: 'all 0.15s ease',
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.background = 'rgba(6, 182, 212, 0.25)';
              e.currentTarget.style.borderColor = 'var(--accent-cyan)';
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.background = 'rgba(6, 182, 212, 0.12)';
              e.currentTarget.style.borderColor = 'rgba(6, 182, 212, 0.35)';
            }}
            title={`View ${matchedCitation.file_path}:${matchedCitation.start_line}-${matchedCitation.end_line} in Explorer`}
          >
            <FileCode size={11} style={{ display: 'inline', flexShrink: 0 }} />
            <span>[Source {citNum}]</span>
          </button>
        );
      } else {
        result.push(
          <span
            key={`cit-${match.index}`}
            style={{
              display: 'inline-block',
              padding: '1px 5px',
              margin: '0 2px',
              background: 'rgba(6, 182, 212, 0.1)',
              borderRadius: '4px',
              color: 'var(--accent-cyan)',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.75rem',
              fontWeight: 600,
            }}
          >
            [Source {citNum}]
          </span>
        );
      }
    } else if (match[3]) {
      // Inline code `code`
      result.push(
        <code
          key={`code-${match.index}`}
          style={{
            background: 'var(--bg-tertiary)',
            border: '1px solid var(--border-subtle)',
            padding: '2px 5px',
            borderRadius: '4px',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.8125rem',
            color: 'var(--accent-cyan)',
            wordBreak: 'break-word',
          }}
        >
          {match[4]}
        </code>
      );
    } else if (match[5]) {
      // Bold + Italic ***text***
      const boldItalicText = match[6] || match[7];
      result.push(
        <strong key={`bi-${match.index}`} style={{ fontStyle: 'italic', color: 'var(--text-primary)' }}>
          {boldItalicText}
        </strong>
      );
    } else if (match[8]) {
      // Bold **text**
      const boldText = match[9] || match[10];
      result.push(
        <strong key={`b-${match.index}`} style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
          {boldText}
        </strong>
      );
    } else if (match[11]) {
      // Strikethrough ~~text~~
      const strikeText = match[12];
      result.push(
        <del key={`del-${match.index}`} style={{ textDecoration: 'line-through', color: 'var(--text-muted)' }}>
          {strikeText}
        </del>
      );
    } else if (match[13]) {
      // Italic *text*
      const italicText = match[14] || match[15];
      result.push(
        <em key={`i-${match.index}`} style={{ fontStyle: 'italic', color: 'var(--text-secondary)' }}>
          {italicText}
        </em>
      );
    } else if (match[16]) {
      // Safe External Link [text](url)
      const linkText = match[17];
      const linkUrl = match[18];
      result.push(
        <a
          key={`a-${match.index}`}
          href={linkUrl}
          target="_blank"
          rel="noopener noreferrer"
          style={{
            color: 'var(--accent-blue)',
            textDecoration: 'underline',
            textUnderlineOffset: '2px',
          }}
        >
          {linkText}
        </a>
      );
    }

    lastIndex = inlineRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    result.push(text.slice(lastIndex));
  }

  return result;
}

// ---------------------------------------------------------------------------
// Nested List Tree Types & Helpers
// ---------------------------------------------------------------------------

interface ListItemNode {
  isOrdered: boolean;
  text: string;
  children: ListItemNode[];
  indent: number;
}

function parseListTree(items: { indent: number; isOrdered: boolean; text: string }[]): ListItemNode[] {
  const root: ListItemNode[] = [];
  const stack: { node: ListItemNode; indent: number }[] = [];

  for (const item of items) {
    const newNode: ListItemNode = {
      isOrdered: item.isOrdered,
      text: item.text,
      children: [],
      indent: item.indent,
    };

    while (stack.length > 0 && stack[stack.length - 1].indent >= item.indent) {
      stack.pop();
    }

    if (stack.length === 0) {
      root.push(newNode);
    } else {
      stack[stack.length - 1].node.children.push(newNode);
    }

    stack.push({ node: newNode, indent: item.indent });
  }

  return root;
}

function renderListTree(
  nodes: ListItemNode[],
  citations?: Citation[],
  onSelectCitation?: (citation: Citation) => void,
  depth: number = 0
): React.ReactNode {
  if (nodes.length === 0) return null;
  const isOrdered = nodes[0].isOrdered;
  const ListTag = isOrdered ? 'ol' : 'ul';

  return (
    <ListTag
      key={`list-depth-${depth}`}
      style={{
        margin: depth === 0 ? '8px 0 10px 0' : '4px 0 4px 18px',
        paddingLeft: isOrdered ? '22px' : '20px',
        color: 'var(--text-primary)',
        lineHeight: '1.6',
        listStyleType: isOrdered
          ? depth === 0 ? 'decimal' : depth === 1 ? 'lower-alpha' : 'lower-roman'
          : depth === 0 ? 'disc' : depth === 1 ? 'circle' : 'square',
      }}
    >
      {nodes.map((node, idx) => (
        <li key={idx} style={{ margin: '4px 0' }}>
          {renderInlineMarkdown(node.text, citations, onSelectCitation)}
          {node.children.length > 0 &&
            renderListTree(node.children, citations, onSelectCitation, depth + 1)}
        </li>
      ))}
    </ListTag>
  );
}

// ---------------------------------------------------------------------------
// Markdown Table Helpers
// ---------------------------------------------------------------------------

function isTableLine(line: string): boolean {
  const trimmed = line.trim();
  return trimmed.startsWith('|') && trimmed.endsWith('|') && trimmed.length > 2;
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|(?:\s*:?-+:?\s*\|)+$/.test(trimmed);
}

function parseTableCells(line: string): string[] {
  const trimmed = line.trim();
  // Strip leading and trailing pipe
  const inner = trimmed.replace(/^\|/, '').replace(/\|$/, '');
  return inner.split('|').map((c) => c.trim());
}

// ---------------------------------------------------------------------------
// Main Markdown Renderer Component
// ---------------------------------------------------------------------------

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({
  content,
  citations,
  onSelectCitation,
}) => {
  if (!content) return null;

  // Split into lines for block-level parsing
  const rawLines = content.split(/\r?\n/);
  const elements: React.ReactNode[] = [];

  let i = 0;
  while (i < rawLines.length) {
    const line = rawLines[i];

    // 1. Fenced Code Block: ```language
    if (line.trim().startsWith('```')) {
      const language = line.trim().slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < rawLines.length && !rawLines[i].trim().startsWith('```')) {
        codeLines.push(rawLines[i]);
        i++;
      }
      // Skip closing ``` if present
      if (i < rawLines.length) {
        i++;
      }
      elements.push(
        <CodeBlock
          key={`codeblock-${elements.length}`}
          code={codeLines.join('\n')}
          language={language}
        />
      );
      continue;
    }

    // 2. Headings: # H1 through ###### H6
    const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const headingText = headingMatch[2];
      const parsedHeading = renderInlineMarkdown(headingText, citations, onSelectCitation);

      switch (level) {
        case 1:
          elements.push(
            <h1
              key={`h-${elements.length}`}
              style={{
                fontSize: '1.25rem',
                fontWeight: 700,
                color: 'var(--text-primary)',
                margin: '18px 0 8px',
                borderBottom: '1px solid var(--border-subtle)',
                paddingBottom: '6px',
              }}
            >
              {parsedHeading}
            </h1>
          );
          break;
        case 2:
          elements.push(
            <h2
              key={`h-${elements.length}`}
              style={{
                fontSize: '1.125rem',
                fontWeight: 700,
                color: 'var(--text-primary)',
                margin: '16px 0 8px',
                borderBottom: '1px solid var(--border-subtle)',
                paddingBottom: '4px',
              }}
            >
              {parsedHeading}
            </h2>
          );
          break;
        case 3:
          elements.push(
            <h3
              key={`h-${elements.length}`}
              style={{
                fontSize: '1.025rem',
                fontWeight: 600,
                color: 'var(--text-primary)',
                margin: '14px 0 6px',
              }}
            >
              {parsedHeading}
            </h3>
          );
          break;
        case 4:
          elements.push(
            <h4
              key={`h-${elements.length}`}
              style={{
                fontSize: '0.925rem',
                fontWeight: 600,
                color: 'var(--accent-cyan)',
                margin: '12px 0 4px',
              }}
            >
              {parsedHeading}
            </h4>
          );
          break;
        case 5:
          elements.push(
            <h5
              key={`h-${elements.length}`}
              style={{
                fontSize: '0.85rem',
                fontWeight: 600,
                color: 'var(--text-secondary)',
                margin: '10px 0 4px',
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
              }}
            >
              {parsedHeading}
            </h5>
          );
          break;
        case 6:
        default:
          elements.push(
            <h6
              key={`h-${elements.length}`}
              style={{
                fontSize: '0.8125rem',
                fontWeight: 600,
                color: 'var(--text-muted)',
                margin: '8px 0 4px',
              }}
            >
              {parsedHeading}
            </h6>
          );
          break;
      }
      i++;
      continue;
    }

    // 3. Horizontal Rule: --- or *** or ___
    if (line.trim().match(/^(?:-{3,}|\*{3,}|_{3,})$/)) {
      elements.push(
        <hr
          key={`hr-${elements.length}`}
          style={{
            border: 'none',
            borderTop: '1px solid var(--border-subtle)',
            margin: '16px 0',
          }}
        />
      );
      i++;
      continue;
    }

    // 4. Tables: | Header | Header | followed by | --- | --- |
    if (isTableLine(line) && i + 1 < rawLines.length && isTableSeparator(rawLines[i + 1])) {
      const headerCells = parseTableCells(line);
      const sepLine = rawLines[i + 1];
      const sepCells = parseTableCells(sepLine);
      const alignments = sepCells.map((s) => {
        if (s.startsWith(':') && s.endsWith(':')) return 'center' as const;
        if (s.endsWith(':')) return 'right' as const;
        return 'left' as const;
      });

      i += 2;
      const rowList: string[][] = [];
      while (i < rawLines.length && isTableLine(rawLines[i])) {
        rowList.push(parseTableCells(rawLines[i]));
        i++;
      }

      elements.push(
        <div
          key={`table-${elements.length}`}
          style={{
            overflowX: 'auto',
            margin: '14px 0',
            maxWidth: '100%',
            borderRadius: '8px',
            border: '1px solid var(--border-subtle)',
            background: 'var(--bg-card)',
          }}
        >
          <table
            style={{
              width: '100%',
              borderCollapse: 'collapse',
              fontSize: '0.8125rem',
              lineHeight: '1.5',
            }}
          >
            <thead>
              <tr style={{ background: 'var(--bg-tertiary)', borderBottom: '1px solid var(--border-subtle)' }}>
                {headerCells.map((cell, cIdx) => (
                  <th
                    key={cIdx}
                    style={{
                      padding: '8px 12px',
                      fontWeight: 600,
                      color: 'var(--text-primary)',
                      textAlign: alignments[cIdx] || 'left',
                      borderRight: cIdx < headerCells.length - 1 ? '1px solid var(--border-subtle)' : 'none',
                    }}
                  >
                    {renderInlineMarkdown(cell, citations, onSelectCitation)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rowList.map((row, rIdx) => (
                <tr
                  key={rIdx}
                  style={{
                    borderBottom: rIdx < rowList.length - 1 ? '1px solid var(--border-subtle)' : 'none',
                    background: rIdx % 2 === 0 ? 'transparent' : 'rgba(255, 255, 255, 0.02)',
                  }}
                >
                  {row.map((cell, cIdx) => (
                    <td
                      key={cIdx}
                      style={{
                        padding: '8px 12px',
                        color: 'var(--text-secondary)',
                        textAlign: alignments[cIdx] || 'left',
                        borderRight: cIdx < row.length - 1 ? '1px solid var(--border-subtle)' : 'none',
                      }}
                    >
                      {renderInlineMarkdown(cell, citations, onSelectCitation)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // 5. Blockquote: > text
    if (line.trim().startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < rawLines.length && rawLines[i].trim().startsWith('>')) {
        quoteLines.push(rawLines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      elements.push(
        <blockquote
          key={`quote-${elements.length}`}
          style={{
            borderLeft: '3px solid var(--accent-cyan)',
            background: 'rgba(6, 182, 212, 0.05)',
            padding: '8px 12px',
            margin: '10px 0',
            borderRadius: '0 6px 6px 0',
            color: 'var(--text-secondary)',
            fontSize: '0.85rem',
            fontStyle: 'italic',
          }}
        >
          {renderInlineMarkdown(quoteLines.join(' '), citations, onSelectCitation)}
        </blockquote>
      );
      continue;
    }

    // 6. Ordered or Unordered Lists (Supports Multi-level / Nested Lists)
    const listMatch = line.match(/^(\s*)([-*+]|\d+\.)\s+(.+)$/);
    if (listMatch) {
      const listItems: { indent: number; isOrdered: boolean; text: string }[] = [];
      while (i < rawLines.length) {
        const itemMatch = rawLines[i].match(/^(\s*)([-*+]|\d+\.)\s+(.+)$/);
        if (!itemMatch) break;
        const leadingIndent = itemMatch[1].length;
        const isOrdered = /\d+\./.test(itemMatch[2]);
        const textContent = itemMatch[3];

        listItems.push({
          indent: leadingIndent,
          isOrdered,
          text: textContent,
        });
        i++;
      }

      const listTree = parseListTree(listItems);
      elements.push(
        <div key={`list-tree-${elements.length}`}>
          {renderListTree(listTree, citations, onSelectCitation, 0)}
        </div>
      );
      continue;
    }

    // 7. Empty Line: paragraph separator
    if (line.trim() === '') {
      i++;
      continue;
    }

    // 8. Regular Paragraph: gather lines until next block element or empty line
    const paraLines: string[] = [];
    while (
      i < rawLines.length &&
      rawLines[i].trim() !== '' &&
      !rawLines[i].trim().startsWith('```') &&
      !rawLines[i].match(/^(#{1,6})\s+(.+)$/) &&
      !rawLines[i].trim().match(/^(?:-{3,}|\*{3,}|_{3,})$/) &&
      !(isTableLine(rawLines[i]) && i + 1 < rawLines.length && isTableSeparator(rawLines[i + 1])) &&
      !rawLines[i].trim().startsWith('>') &&
      !rawLines[i].match(/^(\s*)([-*+]|\d+\.)\s+(.+)$/)
    ) {
      paraLines.push(rawLines[i]);
      i++;
    }

    if (paraLines.length > 0) {
      elements.push(
        <p
          key={`p-${elements.length}`}
          style={{
            margin: '8px 0',
            lineHeight: '1.65',
            color: 'var(--text-primary)',
          }}
        >
          {renderInlineMarkdown(paraLines.join(' '), citations, onSelectCitation)}
        </p>
      );
    } else if (i < rawLines.length) {
      // Strict fallback safeguard: guarantee i always advances even on unhandled edge cases
      i++;
    }
  }

  return (
    <div
      className="markdown-content"
      style={{
        display: 'flex',
        flexDirection: 'column',
        wordBreak: 'break-word',
      }}
    >
      {elements}
    </div>
  );
};
