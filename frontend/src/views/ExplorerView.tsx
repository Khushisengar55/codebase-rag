import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  FolderTree,
  Tag,
  Code2,
  AlertCircle,
  GitFork,
  Loader2,
  RefreshCw,
  AlertTriangle,
  ArrowRight,
  Package,
  FileCode2,
  Activity,
  FlaskConical,
  ShieldAlert,
} from 'lucide-react';
import {
  ExplorerFocusSection,
  IngestionSummary,
  Citation,
  RepoGraphResponse,
  GraphNode,
  ImpactAnalysisResponse,
  CodeReviewRequest,
  CodeReviewResponse,
  ReviewCategory,
  ReviewSeverity,
} from '../types';
import { apiClient, ApiError } from '../api/client';

interface ExplorerViewProps {
  activeRepo: IngestionSummary | null;
  selectedCitation: Citation | null;
  onSelectCitation?: (citation: Citation) => void;
  focusSection?: ExplorerFocusSection;
  focusRequestId?: number;
}

export interface ExplorerSectionRefs {
  source?: HTMLElement | null;
  graph?: HTMLElement | null;
  impact?: HTMLElement | null;
  review?: HTMLElement | null;
}

/**
 * Scroll the requested Explorer section cleanly into view without scrolling to page top
 * when targeting Dependency Graph, Change Impact, or AI Code Review.
 */
export function scrollExplorerSectionIntoView(
  focusSection: ExplorerFocusSection,
  refs: ExplorerSectionRefs
): HTMLElement | null {
  let target: HTMLElement | null = null;
  switch (focusSection) {
    case 'graph':
      target = refs.graph ?? null;
      break;
    case 'impact':
      target = refs.impact ?? null;
      break;
    case 'review':
      target = refs.review ?? null;
      break;
    case 'explorer':
    default:
      target = refs.source ?? null;
      break;
  }
  target?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  return target;
}

const MAX_SVG_NODES = 32;

function getFileTypeChip(filePath?: string | null): { label: string; tone: 'cyan' | 'blue' | 'violet' | 'emerald' | 'amber' | 'neutral' } {
  const lower = (filePath || '').trim().toLowerCase();
  const dot = lower.lastIndexOf('.');
  const ext = dot >= 0 ? lower.slice(dot + 1) : '';
  if (ext === 'py') return { label: 'PY', tone: 'cyan' };
  if (ext === 'ipynb') return { label: 'IPYNB', tone: 'amber' };
  if (ext === 'ts' || ext === 'tsx') return { label: ext.toUpperCase(), tone: 'blue' };
  if (ext === 'js' || ext === 'jsx' || ext === 'mjs') return { label: ext.toUpperCase(), tone: 'amber' };
  if (ext === 'md' || ext === 'rst' || ext === 'txt') return { label: ext.toUpperCase(), tone: 'emerald' };
  if (ext === 'json' || ext === 'yaml' || ext === 'yml' || ext === 'toml') return { label: ext.toUpperCase(), tone: 'violet' };
  if (ext === 'css' || ext === 'scss' || ext === 'html') return { label: ext.toUpperCase(), tone: 'cyan' };
  return { label: ext ? ext.toUpperCase() : 'FILE', tone: 'neutral' };
}

const REVIEW_CATEGORY_OPTIONS: { key: ReviewCategory; label: string }[] = [
  { key: 'security_vulnerabilities', label: 'Security' },
  { key: 'potential_bugs', label: 'Potential Bugs' },
  { key: 'performance_issues', label: 'Performance' },
  { key: 'code_quality_and_maintainability', label: 'Code Quality' },
  { key: 'complexity_and_anti_patterns', label: 'Complexity & Anti-Patterns' },
  { key: 'data_and_error_handling', label: 'Data & Error Handling' },
];

const SEVERITY_ORDER: Record<ReviewSeverity, number> = {
  critical: 0,
  high: 1,
  medium: 2,
  low: 3,
  informational: 4,
};

export const ExplorerView: React.FC<ExplorerViewProps> = ({
  activeRepo,
  selectedCitation,
  onSelectCitation,
  focusSection = 'explorer',
  focusRequestId = 0,
}) => {
  const [graph, setGraph] = useState<RepoGraphResponse | null>(null);
  const [isLoadingGraph, setIsLoadingGraph] = useState(false);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [nodeFilter, setNodeFilter] = useState<'all' | 'file' | 'external'>('all');
  const activeRepoIdRef = useRef<string | null>(null);
  const isMountedRef = useRef(true);
  const sourceSectionRef = useRef<HTMLDivElement | null>(null);
  const graphSectionRef = useRef<HTMLDivElement | null>(null);
  const impactSectionRef = useRef<HTMLDivElement | null>(null);
  const reviewSectionRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (focusRequestId <= 0 && focusSection === 'explorer') {
      return;
    }
    const raf = window.requestAnimationFrame(() => {
      scrollExplorerSectionIntoView(focusSection, {
        source: sourceSectionRef.current,
        graph: graphSectionRef.current,
        impact: impactSectionRef.current,
        review: reviewSectionRef.current,
      });
    });
    return () => window.cancelAnimationFrame(raf);
  }, [focusSection, focusRequestId]);

  // Change Impact Analysis state
  const [impactTargetFile, setImpactTargetFile] = useState('');
  const [impactSymbolsInput, setImpactSymbolsInput] = useState('');
  const [impactValidationError, setImpactValidationError] = useState<string | null>(null);
  const [impactResult, setImpactResult] = useState<ImpactAnalysisResponse | null>(null);
  const [isLoadingImpact, setIsLoadingImpact] = useState(false);
  const [impactError, setImpactError] = useState<string | null>(null);
  const impactInFlightKeyRef = useRef<string | null>(null);

  // AI Code Review state
  const [reviewTargetFile, setReviewTargetFile] = useState('');
  const [reviewCategories, setReviewCategories] = useState<ReviewCategory[]>([]);
  const [reviewMaxFindings, setReviewMaxFindings] = useState<number>(10);
  const [reviewResult, setReviewResult] = useState<CodeReviewResponse | null>(null);
  const [isLoadingReview, setIsLoadingReview] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [lastFailedReviewReq, setLastFailedReviewReq] = useState<CodeReviewRequest | null>(null);
  const reviewInFlightKeyRef = useRef<string | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const fetchGraph = useCallback(async (repoId: string, isCancelled?: () => boolean) => {
    setIsLoadingGraph(true);
    setGraphError(null);
    try {
      const data = await apiClient.getRepoGraph(repoId);
      if (isCancelled?.() || activeRepoIdRef.current !== repoId) return;
      setGraph(data);
      setSelectedNodeId((prev) => {
        if (prev && data.nodes.some((n) => n.id === prev)) return prev;
        if (selectedCitation) {
          const citNodeId = `file:${selectedCitation.file_path}`;
          if (data.nodes.some((n) => n.id === citNodeId)) return citNodeId;
        }
        const firstInternal = data.nodes.find((n) => n.node_type === 'file');
        return firstInternal?.id ?? data.nodes[0]?.id ?? null;
      });
    } catch (err: any) {
      if (isCancelled?.() || activeRepoIdRef.current !== repoId) return;
      setGraph(null);
      setGraphError(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to load repository dependency graph.'
      );
    } finally {
      if (!isCancelled?.() && activeRepoIdRef.current === repoId) {
        setIsLoadingGraph(false);
      }
    }
  }, [selectedCitation]);

  useEffect(() => {
    const repoId = activeRepo?.repo_id ?? null;
    activeRepoIdRef.current = repoId;

    if (!activeRepo || activeRepo.indexing_status !== 'completed') {
      setGraph(null);
      setGraphError(null);
      setSelectedNodeId(null);
      setIsLoadingGraph(false);
      setImpactResult(null);
      setImpactError(null);
      setImpactValidationError(null);
      setIsLoadingImpact(false);
      setImpactTargetFile('');
      setImpactSymbolsInput('');
      impactInFlightKeyRef.current = null;
      setReviewResult(null);
      setReviewError(null);
      setIsLoadingReview(false);
      setReviewTargetFile('');
      setLastFailedReviewReq(null);
      reviewInFlightKeyRef.current = null;
      return;
    }

    let cancelled = false;
    setGraph(null);
    setSelectedNodeId(null);
    setImpactResult(null);
    setImpactError(null);
    setImpactValidationError(null);
    setIsLoadingImpact(false);
    setImpactTargetFile('');
    impactInFlightKeyRef.current = null;
    setReviewResult(null);
    setReviewError(null);
    setIsLoadingReview(false);
    setReviewTargetFile('');
    setLastFailedReviewReq(null);
    reviewInFlightKeyRef.current = null;
    void fetchGraph(activeRepo.repo_id, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [activeRepo?.repo_id, activeRepo?.indexing_status, fetchGraph]);

  useEffect(() => {
    if (!selectedCitation || !graph) return;
    const citNodeId = `file:${selectedCitation.file_path}`;
    if (graph.nodes.some((n) => n.id === citNodeId)) {
      setSelectedNodeId(citNodeId);
    }
  }, [selectedCitation, graph]);

  const filteredNodes = useMemo(() => {
    if (!graph) return [];
    if (nodeFilter === 'all') return graph.nodes;
    return graph.nodes.filter((n) => n.node_type === nodeFilter);
  }, [graph, nodeFilter]);

  const selectedNode: GraphNode | null = useMemo(() => {
    if (!graph || !selectedNodeId) return null;
    return graph.nodes.find((n) => n.id === selectedNodeId) ?? null;
  }, [graph, selectedNodeId]);

  const internalFilePaths = useMemo(() => {
    if (!graph) return [];
    return graph.nodes
      .filter((n) => n.node_type === 'file' && Boolean(n.file_path))
      .map((n) => n.file_path as string)
      .sort();
  }, [graph]);

  useEffect(() => {
    if (selectedNode?.node_type === 'file' && selectedNode.file_path) {
      setImpactTargetFile(selectedNode.file_path);
      setImpactValidationError(null);
    }
  }, [selectedNode?.id, selectedNode?.node_type, selectedNode?.file_path]);

  const runImpactAnalysis = async () => {
    if (!activeRepo || activeRepo.indexing_status !== 'completed') return;
    const cleanFile = impactTargetFile.trim();
    if (!cleanFile) {
      setImpactValidationError('Please select or enter a repository file path to analyze.');
      return;
    }
    setImpactValidationError(null);

    const parsedSymbols = impactSymbolsInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    const targetRepoId = activeRepo.repo_id;
    const requestKey = `${targetRepoId}::${cleanFile}::${parsedSymbols.join(',')}`;
    if (isLoadingImpact || impactInFlightKeyRef.current === requestKey) return;

    impactInFlightKeyRef.current = requestKey;
    setIsLoadingImpact(true);
    setImpactError(null);

    try {
      const data = await apiClient.analyzeChangeImpact({
        repo_id: targetRepoId,
        changed_files: [cleanFile],
        ...(parsedSymbols.length > 0 ? { changed_symbols: parsedSymbols } : {}),
      });
      if (!isMountedRef.current || activeRepoIdRef.current !== targetRepoId) return;
      setImpactResult(data);
    } catch (err: any) {
      if (!isMountedRef.current || activeRepoIdRef.current !== targetRepoId) return;
      setImpactResult(null);
      setImpactError(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to analyze change impact.'
      );
    } finally {
      if (impactInFlightKeyRef.current === requestKey) {
        impactInFlightKeyRef.current = null;
      }
      if (isMountedRef.current && activeRepoIdRef.current === targetRepoId) {
        setIsLoadingImpact(false);
      }
    }
  };

  const toggleReviewCategory = (category: ReviewCategory) => {
    setReviewCategories((prev) =>
      prev.includes(category) ? prev.filter((c) => c !== category) : [...prev, category]
    );
  };

  const executeCodeReview = async (overridePayload?: CodeReviewRequest) => {
    if (!activeRepo || activeRepo.indexing_status !== 'completed') return;

    const payload: CodeReviewRequest = overridePayload
      ? {
        repo_id: overridePayload.repo_id,
        ...('file_path' in overridePayload && overridePayload.file_path !== undefined
          ? { file_path: overridePayload.file_path }
          : {}),
        ...('categories' in overridePayload && overridePayload.categories !== undefined
          ? {
            categories: Array.isArray(overridePayload.categories)
              ? [...overridePayload.categories]
              : overridePayload.categories,
          }
          : {}),
        ...('max_findings' in overridePayload && overridePayload.max_findings !== undefined
          ? { max_findings: overridePayload.max_findings }
          : {}),
      }
      : {
        repo_id: activeRepo.repo_id,
        ...(reviewTargetFile.trim() ? { file_path: reviewTargetFile.trim() } : {}),
        ...(reviewCategories.length > 0 ? { categories: [...reviewCategories] } : {}),
        max_findings: Math.min(25, Math.max(1, reviewMaxFindings)),
      };

    const targetRepoId = payload.repo_id;
    const requestKey = JSON.stringify(payload);
    if (isLoadingReview || reviewInFlightKeyRef.current === requestKey) return;

    reviewInFlightKeyRef.current = requestKey;
    setIsLoadingReview(true);
    setReviewError(null);

    try {
      const data = await apiClient.runCodeReview(payload);
      if (!isMountedRef.current || activeRepoIdRef.current !== targetRepoId) return;
      setReviewResult(data);
      setLastFailedReviewReq(null);
    } catch (err: any) {
      if (!isMountedRef.current || activeRepoIdRef.current !== targetRepoId) return;
      setReviewResult(null);
      setLastFailedReviewReq(payload);
      setReviewError(
        err instanceof ApiError
          ? err.message
          : err?.message || 'Failed to execute AI code review.'
      );
    } finally {
      if (reviewInFlightKeyRef.current === requestKey) {
        reviewInFlightKeyRef.current = null;
      }
      if (isMountedRef.current && activeRepoIdRef.current === targetRepoId) {
        setIsLoadingReview(false);
      }
    }
  };

  const outgoingEdges = useMemo(() => {
    if (!graph || !selectedNodeId) return [];
    return graph.edges.filter((e) => e.source === selectedNodeId);
  }, [graph, selectedNodeId]);

  const incomingEdges = useMemo(() => {
    if (!graph || !selectedNodeId) return [];
    return graph.edges.filter((e) => e.target === selectedNodeId);
  }, [graph, selectedNodeId]);

  // Bounded circular SVG layout for top connected nodes
  const svgLayout = useMemo(() => {
    if (!graph || graph.nodes.length === 0) return { nodes: [], edges: [], positions: new Map<string, { x: number; y: number }>() };
    const sorted = [...graph.nodes].sort(
      (a, b) =>
        b.in_degree + b.out_degree - (a.in_degree + a.out_degree) ||
        (a.node_type === 'file' ? -1 : 1)
    );
    const visibleNodes = sorted.slice(0, MAX_SVG_NODES);
    const visibleIds = new Set(visibleNodes.map((n) => n.id));
    const visibleEdges = graph.edges.filter(
      (e) => visibleIds.has(e.source) && visibleIds.has(e.target)
    );

    const cx = 320;
    const cy = 175;
    const rx = 250;
    const ry = 130;
    const positions = new Map<string, { x: number; y: number }>();
    const count = visibleNodes.length;
    visibleNodes.forEach((n, idx) => {
      if (count === 1) {
        positions.set(n.id, { x: cx, y: cy });
      } else {
        const angle = (2 * Math.PI * idx) / count - Math.PI / 2;
        positions.set(n.id, {
          x: cx + rx * Math.cos(angle),
          y: cy + ry * Math.sin(angle),
        });
      }
    });

    return { nodes: visibleNodes, edges: visibleEdges, positions };
  }, [graph]);
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      <div
        id="explorer-source-section"
        ref={sourceSectionRef}
        className="card"
        style={{
          borderColor: focusSection === 'explorer' && focusRequestId > 0 ? 'var(--border-cyan)' : undefined,
        }}
      >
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
              background: 'var(--accent-cyan-soft)',
              border: '1px solid var(--border-cyan)',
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
            background: 'var(--bg-code)',
            border: '1px solid var(--border-default)',
            borderRadius: '8px',
            overflow: 'hidden',
            display: 'flex',
            flexDirection: 'column',
            minHeight: '380px',
          }}
        >
          <div
            style={{
              height: '42px',
              background: 'var(--bg-code-header)',
              borderBottom: '1px solid var(--border-subtle)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '0 16px',
              fontSize: '0.75rem',
              color: 'var(--text-secondary)',
              fontFamily: 'var(--font-mono)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
              <Code2 size={14} color="var(--accent-cyan)" style={{ flexShrink: 0 }} />
              {selectedCitation && (() => {
                const chip = getFileTypeChip(selectedCitation.file_path);
                return <span className={`file-type-chip ${chip.tone}`}>{chip.label}</span>;
              })()}
              <span style={{ color: 'var(--text-primary)', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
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
                <div style={{ flex: 1, color: 'var(--syntax-text)', overflowX: 'auto' }}>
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

      {/* Static Dependency Graph Section */}
      <div
        id="explorer-graph-section"
        ref={graphSectionRef}
        className="card"
        style={{
          borderColor: focusSection === 'graph' ? 'var(--border-cyan)' : undefined,
        }}
      >
        <div className="card-header">
          <div>
            <div className="card-title">
              <GitFork size={18} color="var(--accent-cyan)" />
              Static Dependency Graph
            </div>
            <div className="card-desc">
              {activeRepo
                ? `Import dependencies & circular checks for ${activeRepo.repo_id}`
                : 'Select or ingest a repository to inspect its file and module dependencies.'}
            </div>
          </div>
          {graph && (
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <span className="badge badge-info">
                {graph.summary.internal_nodes} Files • {graph.summary.external_nodes} External
              </span>
              <span className="badge badge-success">
                {graph.summary.internal_dependencies} Internal • {graph.summary.external_dependencies} External Edges
              </span>
              {graph.summary.circular_dependency_count > 0 && (
                <span className="badge badge-danger">
                  {graph.summary.circular_dependency_count} Cycle(s)
                </span>
              )}
            </div>
          )}
        </div>

        {!activeRepo || activeRepo.indexing_status !== 'completed' ? (
          <div
            style={{
              background: 'var(--bg-tertiary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              padding: '24px',
              textAlign: 'center',
              color: 'var(--text-muted)',
              fontSize: '0.8125rem',
            }}
          >
            Analyze and index a repository first to inspect its dependency graph.
          </div>
        ) : isLoadingGraph ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', padding: '16px', color: 'var(--text-secondary)' }}>
            <Loader2 size={18} className="animate-spin" color="var(--accent-cyan)" />
            <span style={{ fontSize: '0.875rem' }}>Building static dependency graph...</span>
          </div>
        ) : graphError ? (
          <div
            style={{
              border: '1px solid var(--border-rose)',
              background: 'var(--accent-rose-soft)',
              borderRadius: '8px',
              padding: '14px 16px',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: '12px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-rose)', fontSize: '0.875rem' }}>
              <AlertCircle size={18} />
              <span>{graphError}</span>
            </div>
            <button
              type="button"
              onClick={() => void fetchGraph(activeRepo.repo_id)}
              className="btn btn-secondary"
              style={{ padding: '6px 12px', fontSize: '0.8125rem' }}
            >
              <RefreshCw size={14} />
              Retry
            </button>
          </div>
        ) : !graph || graph.nodes.length === 0 ? (
          <div
            style={{
              background: 'var(--bg-tertiary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              padding: '24px',
              textAlign: 'center',
              color: 'var(--text-muted)',
              fontSize: '0.8125rem',
            }}
          >
            No dependency graph nodes were extracted for this repository.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {/* Circular Dependencies Alert (only if backend reports cycles) */}
            {graph.circular_dependencies.length > 0 && (
              <div
                style={{
                  background: 'var(--accent-rose-soft)',
                  border: '1px solid var(--border-rose)',
                  borderRadius: '8px',
                  padding: '12px 16px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.8125rem', fontWeight: 600, color: 'var(--accent-rose)', marginBottom: '6px' }}>
                  <AlertTriangle size={16} />
                  Detected Circular Dependencies ({graph.circular_dependencies.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>
                  {graph.circular_dependencies.map((cycle, idx) => (
                    <div key={idx}>
                      {cycle.join(' → ')} → {cycle[0]}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Interactive SVG Graph Preview */}
            <div
              style={{
                background: 'var(--graph-canvas-bg)',
                border: '1px solid var(--border-default)',
                borderRadius: '8px',
                padding: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px', fontSize: '0.75rem', color: 'var(--text-muted)', flexWrap: 'wrap', gap: '8px' }}>
                <span>
                  Interactive Dependency Map (showing {svgLayout.nodes.length} of {graph.nodes.length} nodes)
                </span>
                <span>Cyan = Internal File • Slate = External Package</span>
              </div>
              <svg viewBox="0 0 640 350" style={{ width: '100%', height: '320px', display: 'block' }}>
                <defs>
                  <pattern id="graph-neural-grid" width="24" height="24" patternUnits="userSpaceOnUse">
                    <path d="M 24 0 L 0 0 0 24" fill="none" stroke="var(--graph-grid)" strokeWidth="1" />
                  </pattern>
                  <marker id="arrow-internal" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--graph-arrow-internal)" />
                  </marker>
                  <marker id="arrow-external" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
                    <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--graph-arrow-external)" />
                  </marker>
                </defs>
                <rect width="640" height="350" fill="url(#graph-neural-grid)" rx="6" />
                {svgLayout.edges.map((edge, idx) => {
                  const p1 = svgLayout.positions.get(edge.source);
                  const p2 = svgLayout.positions.get(edge.target);
                  if (!p1 || !p2) return null;
                  const isHighlighted = edge.source === selectedNodeId || edge.target === selectedNodeId;
                  const isInternal = edge.edge_type === 'internal';
                  return (
                    <line
                      key={`${edge.source}->${edge.target}-${idx}`}
                      x1={p1.x}
                      y1={p1.y}
                      x2={p2.x}
                      y2={p2.y}
                      stroke={isInternal ? 'var(--graph-edge-internal)' : 'var(--graph-edge-external)'}
                      strokeWidth={isHighlighted ? 2.2 : 1}
                      strokeDasharray={isInternal ? undefined : '4 3'}
                      strokeOpacity={isHighlighted ? 0.95 : 0.45}
                      markerEnd={isInternal ? 'url(#arrow-internal)' : 'url(#arrow-external)'}
                    />
                  );
                })}
                {svgLayout.nodes.map((node) => {
                  const pos = svgLayout.positions.get(node.id);
                  if (!pos) return null;
                  const isSelected = node.id === selectedNodeId;
                  const isFile = node.node_type === 'file';
                  const shortLabel = node.label.length > 14 ? `${node.label.slice(0, 12)}…` : node.label;
                  return (
                    <g
                      key={node.id}
                      onClick={() => setSelectedNodeId(node.id)}
                      style={{ cursor: 'pointer' }}
                    >
                      <circle
                        cx={pos.x}
                        cy={pos.y}
                        r={isSelected ? 12 : 8}
                        fill={
                          isFile
                            ? isSelected
                              ? 'var(--graph-node-file-selected)'
                              : 'var(--graph-node-file)'
                            : isSelected
                            ? 'var(--graph-node-ext-selected)'
                            : 'var(--graph-node-ext)'
                        }
                        stroke={
                          isSelected
                            ? 'var(--graph-node-selected-stroke)'
                            : isFile
                            ? 'var(--graph-node-file-stroke)'
                            : 'var(--graph-node-ext-stroke)'
                        }
                        strokeWidth={isSelected ? 2.2 : 1.2}
                      />
                      <text
                        x={pos.x}
                        y={pos.y + 20}
                        textAnchor="middle"
                        fill={isSelected ? 'var(--graph-label-selected)' : 'var(--graph-label)'}
                        fontSize="9"
                        fontWeight={isSelected ? 700 : 500}
                        fontFamily="monospace"
                      >
                        {shortLabel}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Node List + Selected Node Details */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
                gap: '16px',
              }}
            >
              {/* Nodes List */}
              <div
                style={{
                  background: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: '8px',
                  padding: '12px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '10px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <span style={{ fontSize: '0.8125rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    Nodes ({filteredNodes.length})
                  </span>
                  <div style={{ display: 'flex', gap: '4px' }}>
                    {(['all', 'file', 'external'] as const).map((f) => (
                      <button
                        key={f}
                        type="button"
                        onClick={() => setNodeFilter(f)}
                        className={`pill-toggle-btn ${nodeFilter === f ? 'active' : ''}`}
                        style={{
                          padding: '3px 8px',
                          borderRadius: '5px',
                          fontSize: '0.7rem',
                        }}
                      >
                        {f === 'all' ? 'All' : f === 'file' ? 'Files' : 'External'}
                      </button>
                    ))}
                  </div>
                </div>

                <div style={{ maxHeight: '260px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  {filteredNodes.map((n) => {
                    const isSel = n.id === selectedNodeId;
                    const chip = n.node_type === 'file' ? getFileTypeChip(n.file_path || n.label) : null;
                    return (
                      <button
                        key={n.id}
                        type="button"
                        onClick={() => setSelectedNodeId(n.id)}
                        className={`explorer-node-btn ${isSel ? 'active' : ''}`}
                      >
                        <span style={{ display: 'flex', alignItems: 'center', gap: '6px', fontFamily: 'var(--font-mono)', overflow: 'hidden', textOverflow: 'ellipsis', minWidth: 0 }}>
                          {n.node_type === 'file' ? (
                            <FileCode2 size={13} color="var(--accent-cyan)" style={{ flexShrink: 0 }} />
                          ) : (
                            <Package size={13} color="var(--text-muted)" style={{ flexShrink: 0 }} />
                          )}
                          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {n.file_path || n.label}
                          </span>
                        </span>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', flexShrink: 0 }}>
                          {chip && <span className={`file-type-chip ${chip.tone}`}>{chip.label}</span>}
                          <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                            in:{n.in_degree} out:{n.out_degree}
                          </span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Selected Node Inspector */}
              <div
                style={{
                  background: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: '8px',
                  padding: '14px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '12px',
                }}
              >
                {selectedNode ? (
                  <>
                    <div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                        {selectedNode.node_type === 'file' ? 'Internal File Node' : 'External Package Node'}
                        {selectedNode.language ? ` • ${selectedNode.language}` : ''}
                      </div>
                      <div style={{ fontSize: '0.9rem', fontWeight: 600, fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)', marginTop: '2px', wordBreak: 'break-all' }}>
                        {selectedNode.file_path || selectedNode.label}
                      </div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '6px' }}>
                        In-degree: <strong>{selectedNode.in_degree}</strong> • Out-degree: <strong>{selectedNode.out_degree}</strong>{' '}
                        (Internal: {selectedNode.internal_dependency_count}, External: {selectedNode.external_dependency_count})
                      </div>
                    </div>

                    <div>
                      <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '4px' }}>
                        Outgoing Dependencies ({outgoingEdges.length})
                      </div>
                      {outgoingEdges.length === 0 ? (
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>None</div>
                      ) : (
                        <div style={{ maxHeight: '100px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                          {outgoingEdges.map((e, i) => (
                            <div key={i} style={{ fontSize: '0.72rem', fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                              <ArrowRight size={11} color="var(--accent-cyan)" />
                              <span>{e.target.replace(/^(file|ext):/, '')}</span>
                              <span style={{ color: 'var(--text-muted)' }}>({e.edge_type})</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div>
                      <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '4px' }}>
                        Incoming Dependents ({incomingEdges.length})
                      </div>
                      {incomingEdges.length === 0 ? (
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>None</div>
                      ) : (
                        <div style={{ maxHeight: '100px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                          {incomingEdges.map((e, i) => (
                            <div key={i} style={{ fontSize: '0.72rem', fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                              <ArrowRight size={11} color="var(--accent-emerald)" />
                              <span>{e.source.replace(/^file:/, '')}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </>
                ) : (
                  <div style={{ fontSize: '0.8125rem', color: 'var(--text-muted)', margin: 'auto' }}>
                    Select a node to inspect its dependencies.
                  </div>
                )}
              </div>
            </div>

            {graph.unresolved_imports.length > 0 && (
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                Unresolved internal imports ({graph.unresolved_imports.length}):{' '}
                {graph.unresolved_imports
                  .slice(0, 5)
                  .map((u) => `${u.source_file} -> ${u.specifier}`)
                  .join('; ')}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Change Impact Analysis Section */}
      <div
        id="explorer-impact-section"
        ref={impactSectionRef}
        className="card"
        style={{
          borderColor: focusSection === 'impact' ? 'var(--border-cyan)' : undefined,
        }}
      >
        <div className="card-header">
          <div>
            <div className="card-title">
              <Activity size={18} color="var(--accent-cyan)" />
              Change Impact Analysis
            </div>
            <div className="card-desc">
              {activeRepo
                ? 'Trace direct and indirect downstream dependents before modifying a file or symbol.'
                : 'Select or ingest a repository to run static change impact analysis.'}
            </div>
          </div>
          {impactResult && impactResult.repository_id === activeRepo?.repo_id && (
            <span
              className={`badge ${impactResult.impact_level === 'high'
                  ? 'badge-danger'
                  : impactResult.impact_level === 'medium'
                    ? 'badge-warning'
                    : 'badge-success'
                }`}
            >
              Impact Level: {impactResult.impact_level.toUpperCase()}
            </span>
          )}
        </div>

        {!activeRepo || activeRepo.indexing_status !== 'completed' ? (
          <div
            style={{
              background: 'var(--bg-tertiary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              padding: '24px',
              textAlign: 'center',
              color: 'var(--text-muted)',
              fontSize: '0.8125rem',
            }}
          >
            Analyze and index a repository first to run Change Impact Analysis.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {/* Target File & Symbol Form */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                gap: '12px',
                alignItems: 'end',
              }}
            >
              <div className="form-group" style={{ margin: 0 }}>
                <label className="input-label" htmlFor="impact-file-select">
                  Target Changed File
                </label>
                {internalFilePaths.length > 0 ? (
                  <select
                    id="impact-file-select"
                    className={`input-field ${impactValidationError ? 'error' : ''}`}
                    value={impactTargetFile}
                    onChange={(e) => {
                      setImpactTargetFile(e.target.value);
                      if (impactValidationError) setImpactValidationError(null);
                    }}
                    disabled={isLoadingImpact}
                  >
                    <option value="">Select a repository file...</option>
                    {internalFilePaths.map((fp) => (
                      <option key={fp} value={fp}>
                        {fp}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id="impact-file-select"
                    type="text"
                    className={`input-field ${impactValidationError ? 'error' : ''}`}
                    placeholder="e.g. ML_From_Scratch/KNN/KNN.py"
                    value={impactTargetFile}
                    onChange={(e) => {
                      setImpactTargetFile(e.target.value);
                      if (impactValidationError) setImpactValidationError(null);
                    }}
                    disabled={isLoadingImpact}
                  />
                )}
              </div>

              <div className="form-group" style={{ margin: 0 }}>
                <label className="input-label" htmlFor="impact-symbols-input">
                  Changed Symbols (optional, comma-separated)
                </label>
                <input
                  id="impact-symbols-input"
                  type="text"
                  className="input-field"
                  placeholder="e.g. KNN, fit"
                  value={impactSymbolsInput}
                  onChange={(e) => setImpactSymbolsInput(e.target.value)}
                  disabled={isLoadingImpact}
                />
              </div>

              <div>
                <button
                  type="button"
                  onClick={() => void runImpactAnalysis()}
                  className="btn btn-primary"
                  disabled={isLoadingImpact || !impactTargetFile.trim()}
                  style={{ width: '100%' }}
                >
                  {isLoadingImpact ? (
                    <>
                      <Loader2 size={16} className="animate-spin" />
                      Analyzing Impact...
                    </>
                  ) : (
                    <>
                      <Activity size={16} />
                      Analyze Impact
                    </>
                  )}
                </button>
              </div>
            </div>

            {impactValidationError && <span className="form-error">{impactValidationError}</span>}

            {/* Error State with Retry */}
            {impactError && !isLoadingImpact && (
              <div
                style={{
                  border: '1px solid var(--border-rose)',
                  background: 'var(--accent-rose-soft)',
                  borderRadius: '8px',
                  padding: '14px 16px',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '12px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-rose)', fontSize: '0.875rem' }}>
                  <AlertCircle size={18} />
                  <span>{impactError}</span>
                </div>
                <button
                  type="button"
                  onClick={() => void runImpactAnalysis()}
                  className="btn btn-secondary"
                  style={{ padding: '6px 12px', fontSize: '0.8125rem' }}
                >
                  <RefreshCw size={14} />
                  Retry
                </button>
              </div>
            )}

            {/* Impact Results */}
            {impactResult && impactResult.repository_id === activeRepo.repo_id && !isLoadingImpact && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
                    gap: '10px',
                  }}
                >
                  {[
                    { label: 'Direct Dependents', value: impactResult.summary.direct_count, accent: 'var(--chart-cyan)' },
                    { label: 'Indirect Dependents', value: impactResult.summary.indirect_count, accent: 'var(--chart-blue)' },
                    { label: 'Max Depth', value: impactResult.summary.max_dependency_depth, accent: 'var(--chart-violet)' },
                    { label: 'Affected Tests', value: impactResult.summary.affected_tests_count, accent: 'var(--chart-emerald)' },
                  ].map((m) => (
                    <div
                      key={m.label}
                      className="kpi-tile"
                      style={{
                        padding: '10px 12px',
                        borderTop: `3px solid ${m.accent}`,
                      }}
                    >
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                        {m.label}
                      </div>
                      <div style={{ fontSize: '1.125rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px' }}>
                        {m.value}
                      </div>
                    </div>
                  ))}
                </div>

                {impactResult.summary.classification_rationale && (
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                    {impactResult.summary.classification_rationale}
                  </div>
                )}

                {impactResult.unknown_files.length > 0 && (
                  <div style={{ fontSize: '0.75rem', color: 'var(--accent-amber)' }}>
                    Unindexed target file(s): {impactResult.unknown_files.join(', ')}
                  </div>
                )}

                {impactResult.summary.total_affected_files === 0 ? (
                  <div
                    style={{
                      background: 'var(--bg-tertiary)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '8px',
                      padding: '16px',
                      fontSize: '0.8125rem',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    No static downstream dependents were found for <code>{impactResult.analyzed_files.join(', ') || impactTargetFile}</code>.
                  </div>
                ) : (
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
                      gap: '14px',
                    }}
                  >
                    {/* Direct Impact */}
                    <div
                      style={{
                        background: 'var(--bg-tertiary)',
                        border: '1px solid var(--border-cyan)',
                        borderRadius: '8px',
                        padding: '12px',
                      }}
                    >
                      <div style={{ fontSize: '0.8125rem', fontWeight: 600, color: 'var(--accent-cyan)', marginBottom: '8px' }}>
                        Direct Impact (Depth 1) — {impactResult.directly_affected_files.length}
                      </div>
                      {impactResult.directly_affected_files.length === 0 ? (
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>None</div>
                      ) : (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                          {impactResult.directly_affected_files.map((item) => (
                            <div
                              key={item.file_path}
                              style={{
                                background: 'var(--bg-glass-strong)',
                                border: '1px solid var(--border-subtle)',
                                boxShadow: 'var(--shadow-sm)',
                                borderRadius: '8px',
                                padding: '8px 10px',
                                fontSize: '0.75rem',
                              }}
                            >
                              <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)', fontWeight: 600 }}>
                                {item.file_path}
                              </div>
                              <div style={{ color: 'var(--text-muted)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontSize: '0.7rem' }}>
                                Path: {item.dependency_path.join(' → ')}
                              </div>
                              {item.matched_symbols.length > 0 && (
                                <div style={{ color: 'var(--accent-emerald)', marginTop: '3px', fontSize: '0.7rem' }}>
                                  Matched symbols: {item.matched_symbols.join(', ')}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Indirect Impact */}
                    <div
                      style={{
                        background: 'var(--bg-tertiary)',
                        border: '1px solid var(--border-violet)',
                        borderRadius: '8px',
                        padding: '12px',
                      }}
                    >
                      <div style={{ fontSize: '0.8125rem', fontWeight: 600, color: 'var(--accent-blue)', marginBottom: '8px' }}>
                        Indirect Impact (Depth ≥ 2) — {impactResult.indirectly_affected_files.length}
                      </div>
                      {impactResult.indirectly_affected_files.length === 0 ? (
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>None</div>
                      ) : (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                          {impactResult.indirectly_affected_files.map((item) => (
                            <div
                              key={item.file_path}
                              style={{
                                background: 'var(--bg-glass-strong)',
                                border: '1px solid var(--border-subtle)',
                                boxShadow: 'var(--shadow-sm)',
                                borderRadius: '8px',
                                padding: '8px 10px',
                                fontSize: '0.75rem',
                              }}
                            >
                              <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                                <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)', fontWeight: 600 }}>
                                  {item.file_path}
                                </span>
                                <span style={{ color: 'var(--text-muted)', fontSize: '0.7rem' }}>Depth {item.depth}</span>
                              </div>
                              <div style={{ color: 'var(--text-muted)', marginTop: '3px', fontFamily: 'var(--font-mono)', fontSize: '0.7rem' }}>
                                Path: {item.dependency_path.join(' → ')}
                              </div>
                              {item.matched_symbols.length > 0 && (
                                <div style={{ color: 'var(--accent-emerald)', marginTop: '3px', fontSize: '0.7rem' }}>
                                  Matched symbols: {item.matched_symbols.join(', ')}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {impactResult.affected_tests.length > 0 && (
                  <div
                    style={{
                      background: 'var(--bg-tertiary)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '8px',
                      padding: '10px 12px',
                      fontSize: '0.75rem',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 600, color: 'var(--accent-emerald)', marginBottom: '4px' }}>
                      <FlaskConical size={14} />
                      Potentially Affected Tests ({impactResult.affected_tests.length})
                    </div>
                    <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                      {impactResult.affected_tests.join(', ')}
                    </div>
                  </div>
                )}

                {impactResult.limitations.length > 0 && (
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    Limitations: {impactResult.limitations.join(' ')}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* AI Code Review Section */}
      <div
        id="explorer-review-section"
        ref={reviewSectionRef}
        className="card"
        style={{
          borderColor: focusSection === 'review' ? 'var(--border-cyan)' : undefined,
        }}
      >
        <div className="card-header">
          <div>
            <div className="card-title">
              <ShieldAlert size={18} color="var(--accent-cyan)" />
              AI Code Review
            </div>
            <div className="card-desc">
              {activeRepo
                ? 'Evidence-backed security, bug, performance, and maintainability review with verified citations.'
                : 'Select or ingest a repository to run an evidence-backed AI code review.'}
            </div>
          </div>
          {reviewResult && reviewResult.repository_id === activeRepo?.repo_id && (
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <span
                className={`badge ${reviewResult.review_scope === 'partial_repository' || reviewResult.review_scope === 'partial_file'
                    ? 'badge-warning'
                    : reviewResult.review_scope === 'empty'
                      ? 'badge-danger'
                      : 'badge-info'
                  }`}
              >
                Scope: {reviewResult.review_scope.replace('_', ' ')}
              </span>
              <span className="badge badge-success">
                {reviewResult.findings.length} {reviewResult.findings.length === 1 ? 'Finding' : 'Findings'}
              </span>
            </div>
          )}
        </div>

        {!activeRepo || activeRepo.indexing_status !== 'completed' ? (
          <div
            style={{
              background: 'var(--bg-tertiary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              padding: '24px',
              textAlign: 'center',
              color: 'var(--text-muted)',
              fontSize: '0.8125rem',
            }}
          >
            Analyze and index a repository first to run AI Code Review.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {/* Review Configuration Controls */}
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                gap: '12px',
                alignItems: 'end',
              }}
            >
              <div className="form-group" style={{ margin: 0 }}>
                <label className="input-label" htmlFor="review-file-select">
                  Review Scope (Optional Specific File)
                </label>
                {internalFilePaths.length > 0 ? (
                  <select
                    id="review-file-select"
                    className="input-field"
                    value={reviewTargetFile}
                    onChange={(e) => setReviewTargetFile(e.target.value)}
                    disabled={isLoadingReview}
                  >
                    <option value="">Entire Repository (within retrieval limits)</option>
                    {internalFilePaths.map((fp) => (
                      <option key={fp} value={fp}>
                        {fp}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id="review-file-select"
                    type="text"
                    className="input-field"
                    placeholder="Leave empty for repo review, or enter file path"
                    value={reviewTargetFile}
                    onChange={(e) => setReviewTargetFile(e.target.value)}
                    disabled={isLoadingReview}
                  />
                )}
              </div>

              <div className="form-group" style={{ margin: 0 }}>
                <label className="input-label" htmlFor="review-max-findings">
                  Max Findings (1–25)
                </label>
                <input
                  id="review-max-findings"
                  type="number"
                  min={1}
                  max={25}
                  className="input-field"
                  value={reviewMaxFindings}
                  onChange={(e) =>
                    setReviewMaxFindings(Math.min(25, Math.max(1, Number(e.target.value) || 10)))
                  }
                  disabled={isLoadingReview}
                />
              </div>

              <div>
                <button
                  type="button"
                  onClick={() => void executeCodeReview()}
                  className="btn btn-primary"
                  disabled={isLoadingReview}
                  style={{ width: '100%' }}
                >
                  {isLoadingReview ? (
                    <>
                      <Loader2 size={16} className="animate-spin" />
                      Running AI Code Review...
                    </>
                  ) : (
                    <>
                      <ShieldAlert size={16} />
                      Run AI Code Review
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Optional Category Filter Pills */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', alignItems: 'center' }}>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginRight: '4px' }}>
                Categories (all if none selected):
              </span>
              {REVIEW_CATEGORY_OPTIONS.map((cat) => {
                const active = reviewCategories.includes(cat.key);
                return (
                  <button
                    key={cat.key}
                    type="button"
                    disabled={isLoadingReview}
                    onClick={() => toggleReviewCategory(cat.key)}
                    className={`pill-toggle-btn ${active ? 'active' : ''}`}
                    style={{
                      padding: '4px 10px',
                      borderRadius: '999px',
                      fontSize: '0.72rem',
                      fontWeight: active ? 600 : 500,
                    }}
                  >
                    {cat.label}
                  </button>
                );
              })}
            </div>

            {/* Error State with Retry */}
            {reviewError && !isLoadingReview && (
              <div
                style={{
                  border: '1px solid var(--border-rose)',
                  background: 'var(--accent-rose-soft)',
                  borderRadius: '8px',
                  padding: '14px 16px',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '12px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-rose)', fontSize: '0.875rem' }}>
                  <AlertCircle size={18} />
                  <span>{reviewError}</span>
                </div>
                <button
                  type="button"
                  onClick={() => void executeCodeReview(lastFailedReviewReq ?? undefined)}
                  className="btn btn-secondary"
                  style={{ padding: '6px 12px', fontSize: '0.8125rem' }}
                >
                  <RefreshCw size={14} />
                  Retry
                </button>
              </div>
            )}

            {/* Review Results */}
            {reviewResult && reviewResult.repository_id === activeRepo.repo_id && !isLoadingReview && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                {/* Partial Coverage Notice */}
                {(reviewResult.review_scope === 'partial_repository' ||
                  reviewResult.review_scope === 'partial_file') && (
                    <div
                      style={{
                        background: 'var(--accent-amber-soft)',
                        border: '1px solid var(--border-amber)',
                        borderRadius: '8px',
                        padding: '10px 14px',
                        fontSize: '0.8rem',
                        color: 'var(--accent-amber)',
                        display: 'flex',
                        alignItems: 'flex-start',
                        gap: '8px',
                      }}
                    >
                      <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                      <span>
                        Partial coverage ({reviewResult.review_scope.replace('_', ' ')}): analyzed{' '}
                        {reviewResult.analyzed_files.length}
                        {reviewResult.review_scope === 'partial_repository' &&
                        reviewResult.execution_metadata.total_repo_files
                          ? ` of ${reviewResult.execution_metadata.total_repo_files}`
                          : ''}{' '}
                        file(s) ({reviewResult.execution_metadata.chunks_analyzed ?? 'N/A'} chunks
                        {reviewResult.execution_metadata.batches_executed
                          ? ` across ${reviewResult.execution_metadata.batches_executed} batch(es)`
                          : ''}
                        ) within AI provider limits.
                      </span>
                    </div>
                  )}

                {/* Severity & Category Summaries */}
                {(Object.keys(reviewResult.severity_summary).length > 0 ||
                  Object.keys(reviewResult.category_summary).length > 0) && (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                      {Object.entries(reviewResult.severity_summary).map(([sev, cnt]) => (
                        <span
                          key={sev}
                          className={`badge ${sev === 'critical' || sev === 'high'
                              ? 'badge-danger'
                              : sev === 'medium'
                                ? 'badge-warning'
                                : 'badge-info'
                            }`}
                        >
                          {sev}: {cnt}
                        </span>
                      ))}
                      {Object.entries(reviewResult.category_summary).map(([cat, cnt]) => (
                        <span
                          key={cat}
                          style={{
                            background: 'var(--bg-tertiary)',
                            border: '1px solid var(--border-subtle)',
                            padding: '3px 9px',
                            borderRadius: '999px',
                            fontSize: '0.72rem',
                            color: 'var(--text-secondary)',
                          }}
                        >
                          {cat}: <strong style={{ color: 'var(--text-primary)' }}>{cnt}</strong>
                        </span>
                      ))}
                    </div>
                  )}

                {/* Insufficient / Partial Coverage Notice */}
                {reviewResult.insufficient_evidence && (
                  <div
                    style={{
                      background: 'var(--bg-tertiary)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '8px',
                      padding: '16px',
                      fontSize: '0.8125rem',
                      color: 'var(--accent-amber)',
                    }}
                  >
                    {reviewResult.findings.length > 0
                      ? 'Partial review warning: most analysis batches did not return usable structured output. Displaying only verified findings from completed batches.'
                      : 'Insufficient verified evidence to produce grounded code review findings for the selected scope.'}
                  </div>
                )}

                {!reviewResult.insufficient_evidence && reviewResult.findings.length === 0 && (
                  <div
                    style={{
                      background: 'var(--bg-tertiary)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: '8px',
                      padding: '16px',
                      fontSize: '0.8125rem',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    No verified issues were identified across the {reviewResult.analyzed_files.length} analyzed file(s).
                  </div>
                )}

                {reviewResult.findings.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                    {[...reviewResult.findings]
                      .sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity])
                      .map((f) => {
                        const sevAccent =
                          f.severity === 'critical' || f.severity === 'high'
                            ? 'var(--accent-rose)'
                            : f.severity === 'medium'
                              ? 'var(--accent-amber)'
                              : 'var(--accent-cyan)';
                        const fileChip = getFileTypeChip(f.file_path);
                        return (
                        <div
                          key={f.finding_id}
                          style={{
                            background: 'var(--bg-glass-strong)',
                            border: '1px solid var(--border-subtle)',
                            borderLeft: `3px solid ${sevAccent}`,
                            boxShadow: 'var(--shadow-sm)',
                            borderRadius: '10px',
                            padding: '14px',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: '8px',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                              <span
                                className={`badge ${f.severity === 'critical' || f.severity === 'high'
                                    ? 'badge-danger'
                                    : f.severity === 'medium'
                                      ? 'badge-warning'
                                      : 'badge-info'
                                  }`}
                              >
                                {f.severity.toUpperCase()}
                              </span>
                              <span style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                                {f.finding_id}: {f.title}
                              </span>
                            </div>
                            <div style={{ display: 'flex', gap: '6px', fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                              <span>{f.category}</span>
                              <span>•</span>
                              <span>confidence: {f.confidence}</span>
                            </div>
                          </div>

                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap', fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>
                            <span className={`file-type-chip ${fileChip.tone}`}>{fileChip.label}</span>
                            <span>
                              {f.file_path}
                              {f.start_line != null && f.end_line != null && f.start_line > 0 && f.end_line >= f.start_line
                                ? `:${f.start_line}-${f.end_line}`
                                : ''}
                            </span>
                          </div>

                          <div style={{ fontSize: '0.8125rem', color: 'var(--text-primary)' }}>
                            {f.description}
                          </div>

                          {f.code_evidence && (
                            <pre
                              className="code-block"
                              style={{
                                margin: 0,
                                padding: '10px 12px',
                                fontSize: '0.75rem',
                                overflowX: 'auto',
                                background: 'var(--bg-code)',
                                border: '1px solid var(--border-default)',
                                borderRadius: '6px',
                              }}
                            >
                              {f.code_evidence}
                            </pre>
                          )}

                          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                            <strong>Why:</strong> {f.explanation}
                          </div>
                          <div style={{ fontSize: '0.78rem', color: 'var(--accent-emerald)' }}>
                            <strong>Recommendation:</strong> {f.recommended_remediation}
                          </div>

                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px', paddingTop: '4px' }}>
                            <button
                              type="button"
                              onClick={() => {
                                onSelectCitation?.(f.citation);
                                window.scrollTo({ top: 0, behavior: 'smooth' });
                              }}
                              className="citation-card"
                              style={{
                                padding: '4px 10px',
                                fontSize: '0.72rem',
                                fontFamily: 'var(--font-mono)',
                                color: 'var(--accent-cyan)',
                                cursor: onSelectCitation ? 'pointer' : 'default',
                              }}
                            >
                              Citation [{f.citation.citation_id}] {f.citation.file_path}:{f.citation.start_line}-{f.citation.end_line}
                            </button>
                          </div>
                        </div>
                        );
                      })}
                  </div>
                )}

                {reviewResult.analyzed_files.length > 0 && (
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-secondary)' }}>
                    Analyzed files ({reviewResult.analyzed_files.length}):{' '}
                    <span style={{ fontFamily: 'var(--font-mono)' }}>
                      {reviewResult.analyzed_files.join(', ')}
                    </span>
                  </div>
                )}

                {reviewResult.limitations.length > 0 && (
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    Limitations: {reviewResult.limitations.join(' ')}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
