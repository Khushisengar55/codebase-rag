export type NavTab = 'dashboard' | 'analyzer' | 'chat' | 'explorer';

export type ExplorerFocusSection = 'explorer' | 'graph' | 'impact' | 'review';

export interface IngestionSummary {
  repo_id: string;
  repo_url: string;
  total_files_discovered: number;
  supported_files: number;
  ignored_files: number;
  files_processed: number;
  language_counts: Record<string, number>;
  status: string;
  ingestion_status: string;
  indexing_status: string;
  total_chunks: number;
  indexed_chunks: number;
  indexing_error?: string | null;
  error?: string | null;
}

export interface IngestRequest {
  repo_url: string;
}

export type IngestionSourceMode = 'github' | 'local';

export interface LocalUploadFileItem {
  file: File;
  relativePath: string;
}

export interface UploadSessionCreateRequest {
  folder_name?: string;
  total_files: number;
  total_bytes: number;
}

export interface UploadSessionResponse {
  session_id: string;
  folder_name: string;
  status: 'open' | 'finalized' | 'cancelled' | 'failed';
  expected_total_files: number;
  expected_total_bytes: number;
  uploaded_files_count: number;
  staged_files_count: number;
  ignored_files_count: number;
  uploaded_bytes: number;
  completed_batches: number[];
  max_batch_files: number;
  max_batch_bytes: number;
  max_total_files: number;
  max_total_bytes: number;
  created_at: string;
  expires_at: string;
}

export interface UploadBatchResponse {
  session_id: string;
  batch_index: number;
  batch_files_received: number;
  batch_files_staged: number;
  batch_files_ignored: number;
  batch_bytes_received: number;
  uploaded_files_count: number;
  staged_files_count: number;
  ignored_files_count: number;
  uploaded_bytes: number;
  already_committed: boolean;
}

export interface UploadSessionFinalizeRequest {
  session_id: string;
}

export type IngestionStage =
  | 'queued'
  | 'cloning'
  | 'scanning'
  | 'parsing'
  | 'embedding'
  | 'indexing'
  | 'cancelling'
  | 'cancelled'
  | 'completed'
  | 'failed';

export interface IngestionStatusResponse {
  repo_id: string;
  repo_url: string;
  current_stage: IngestionStage;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress_percentage: number;
  processed_files: number;
  total_files: number;
  processed_chunks: number;
  total_chunks: number;
  indexed_chunks: number;
  error_message?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  summary?: IngestionSummary | null;
}

export interface Citation {
  citation_id: number;
  file_path: string;
  start_line: number;
  end_line: number;
  symbol_name: string | null;
  symbol_type: string;
  chunk_id: string;
  snippet: string;
}

export type SearchMode = 'hybrid' | 'semantic';

export interface ChatRequest {
  repo_id: string;
  question: string;
  top_k?: number;
  search_mode?: SearchMode;
  session_id?: string;
}

export type EvidenceScope = 'project_level' | 'partial' | 'insufficient';

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  retrieved_chunks_count: number;
  distinct_files_count?: number;
  evidence_scope?: EvidenceScope;
  query_intent?: string;
  retrieval_passes?: number;
  context_tokens_used?: number;
  repo_id: string;
  session_id?: string | null;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  citations?: Citation[];
  retrievedCount?: number;
  distinctFilesCount?: number;
  evidenceScope?: EvidenceScope;
  queryIntent?: string;
  retrievalPasses?: number;
  searchMode?: SearchMode;
  failedQuestion?: string;
  isError?: boolean;
  localState?: 'pending' | 'error';
}

export interface HealthResponse {
  status: string;
}

// ---------------------------------------------------------------------------
// Repository Analytics
// ---------------------------------------------------------------------------

export interface RepoAnalyticsSummary {
  total_indexed_chunks: number;
  unique_files: number;
  average_chunks_per_file: number;
  total_indexed_lines: number | null;
}

export interface FileChunkMetric {
  file_path: string;
  language: string;
  chunk_count: number;
  indexed_lines?: number | null;
}

export interface SymbolCounts {
  functions: number;
  classes: number;
  methods: number;
  blocks: number;
}

export interface NotebookStatistics {
  notebook_files: number;
  notebook_chunks: number;
  source_files: number;
  source_chunks: number;
  notebook_code_cells: number;
  notebook_markdown_cells: number;
}

export interface RepoAnalyticsResponse {
  repository_id: string;
  summary: RepoAnalyticsSummary;
  language_distribution: Record<string, number>;
  language_file_distribution: Record<string, number>;
  file_type_distribution: Record<string, number>;
  symbol_distribution: Record<string, number>;
  symbol_counts: SymbolCounts;
  top_files: FileChunkMetric[];
  notebook_statistics: NotebookStatistics;
  available_metrics: string[];
  missing_metrics: string[];
}

// ---------------------------------------------------------------------------
// Dependency Graph
// ---------------------------------------------------------------------------

export interface GraphNode {
  id: string;
  label: string;
  node_type: 'file' | 'external';
  file_path?: string | null;
  language?: string | null;
  in_degree: number;
  out_degree: number;
  internal_dependency_count: number;
  external_dependency_count: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  edge_type: 'internal' | 'external';
  import_statements: string[];
}

export interface UnresolvedImport {
  source_file: string;
  specifier: string;
  reason: string;
}

export interface GraphSummary {
  total_files: number;
  total_nodes: number;
  internal_nodes: number;
  external_nodes: number;
  total_edges: number;
  internal_dependencies: number;
  external_dependencies: number;
  circular_dependency_count: number;
  unresolved_import_count: number;
}

export interface RepoGraphResponse {
  repository_id: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  summary: GraphSummary;
  circular_dependencies: string[][];
  unresolved_imports: UnresolvedImport[];
}

// ---------------------------------------------------------------------------
// Change Impact Analysis
// ---------------------------------------------------------------------------

export interface ImpactAnalysisRequest {
  repo_id: string;
  changed_files: string[];
  changed_symbols?: string[] | null;
}

export interface ImpactedFileItem {
  file_path: string;
  depth: number;
  dependency_path: string[];
  matched_symbols: string[];
  evidence_type: 'confirmed_dependency' | 'confirmed_dependency_and_symbol';
}

export interface ImpactSummary {
  analyzed_files_count: number;
  unknown_files_count: number;
  direct_count: number;
  indirect_count: number;
  total_affected_files: number;
  affected_tests_count: number;
  max_dependency_depth: number;
  classification_rationale: string;
}

export interface ImpactAnalysisResponse {
  repository_id: string;
  analyzed_files: string[];
  unknown_files: string[];
  directly_affected_files: ImpactedFileItem[];
  indirectly_affected_files: ImpactedFileItem[];
  affected_tests: string[];
  impact_level: 'low' | 'medium' | 'high';
  dependency_paths: Record<string, string[]>;
  potential_semantic_references: string[];
  summary: ImpactSummary;
  limitations: string[];
}

// ---------------------------------------------------------------------------
// RAG Evaluation & Telemetry
// ---------------------------------------------------------------------------

export interface EvalDatasetItem {
  query: string;
  repo_id?: string | null;
  relevant_files?: string[];
  relevant_chunk_ids?: string[];
  expected_symbols?: string[];
}

export interface EvalRunRequest {
  repo_id: string;
  dataset: EvalDatasetItem[];
  top_k?: number;
  search_mode?: SearchMode;
}

export interface EvalItemResult {
  query: string;
  repo_id: string;
  has_ground_truth: boolean;
  precision_at_k?: number | null;
  recall_at_k?: number | null;
  reciprocal_rank?: number | null;
  symbol_hit?: boolean | null;
  retrieval_latency_ms: number;
  retrieved_count: number;
  retrieved_files: string[];
  retrieved_chunk_ids: string[];
}

export interface EvalRetrievalSummary {
  total_examples: number;
  evaluated_with_ground_truth: number;
  missing_ground_truth_count: number;
  precision_at_k?: number | null;
  recall_at_k?: number | null;
  mrr?: number | null;
  symbol_hit_rate?: number | null;
  avg_retrieval_latency_ms: number;
  zero_hit_count: number;
}

export interface EvalRunResponse {
  repository_id: string;
  search_mode: string;
  top_k: number;
  summary: EvalRetrievalSummary;
  results: EvalItemResult[];
  limitations: string[];
}

export interface EvalTelemetryMetricsResponse {
  repository_id?: string | null;
  total_queries: number;
  avg_retrieval_latency_ms: number;
  avg_total_latency_ms: number;
  avg_citation_coverage: number;
  cited_answer_rate: number;
  insufficient_evidence_rate: number;
  search_mode_breakdown: Record<string, number>;
  recent_records: Record<string, unknown>[];
}

// ---------------------------------------------------------------------------
// AI Code Review
// ---------------------------------------------------------------------------

export type ReviewCategory =
  | 'security_vulnerabilities'
  | 'potential_bugs'
  | 'performance_issues'
  | 'code_quality_and_maintainability'
  | 'complexity_and_anti_patterns'
  | 'data_and_error_handling';

export type ReviewSeverity = 'critical' | 'high' | 'medium' | 'low' | 'informational';
export type ReviewConfidence = 'confirmed' | 'likely' | 'potential';

export interface CodeReviewRequest {
  repo_id: string;
  file_path?: string | null;
  categories?: ReviewCategory[] | null;
  max_findings?: number;
}

export interface CodeReviewFinding {
  finding_id: string;
  category: ReviewCategory;
  severity: ReviewSeverity;
  title: string;
  description: string;
  file_path: string;
  start_line?: number | null;
  end_line?: number | null;
  code_evidence: string;
  explanation: string;
  recommended_remediation: string;
  confidence: ReviewConfidence;
  citation: Citation;
}

export interface CodeReviewResponse {
  repository_id: string;
  review_scope: 'full_repository' | 'partial_repository' | 'file' | 'partial_file' | 'empty';
  analyzed_files: string[];
  findings: CodeReviewFinding[];
  severity_summary: Record<string, number>;
  category_summary: Record<string, number>;
  insufficient_evidence: boolean;
  limitations: string[];
  execution_metadata: Record<string, string | number>;
}

// ---------------------------------------------------------------------------
// Project-Level Understanding & Hierarchical Overview
// ---------------------------------------------------------------------------

export interface FileSummaryItem {
  file_path: string;
  language: string;
  role: string;
  line_span: [number, number];
  chunk_count: number;
  key_symbols: string[];
  summary: string;
  chunk_id: string;
}

export interface ModuleSummaryItem {
  module_path: string;
  file_count: number;
  languages: string[];
  key_files: string[];
  key_symbols: string[];
  internal_dependencies: string[];
  external_dependencies: string[];
  summary: string;
  citations: Citation[];
}

export interface ProjectInventory {
  total_eligible_files: number;
  total_chunks: number;
  directory_tree: string[];
  languages: Record<string, number>;
  file_extensions: Record<string, number>;
  main_modules: string[];
  important_symbols: string[];
  dependency_manifests: string[];
  config_files: string[];
  documentation_files: string[];
  entry_points: string[];
  internal_dependency_edges: number;
  external_packages: string[];
}

export interface ProjectOverviewResponse {
  repository_id: string;
  repo_fingerprint: string;
  generated_at: string;
  summarization_mode: 'hierarchical_llm' | 'hierarchical_structural';
  project_purpose: string;
  architecture_overview: string;
  frontend_technologies: string[];
  backend_technologies: string[];
  database_technologies: string[];
  api_structure: string[];
  important_workflows: string[];
  inventory: ProjectInventory;
  module_summaries: ModuleSummaryItem[];
  file_summaries: FileSummaryItem[];
  limitations: string[];
  citations: Citation[];
}

export type AuthViewMode = 'login' | 'signup' | 'forgot-password' | 'reset-password';

export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  bio: string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: 'bearer';
  expires_in: number;
  user: UserProfile;
}

export interface SignupPayload {
  email: string;
  password: string;
  full_name: string;
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface ForgotPasswordPayload {
  email: string;
}

export interface ResetPasswordPayload {
  token: string;
  new_password: string;
}

export interface MessageResponse {
  message: string;
}

export interface LegacyRepoClaimPayload {
  display_name?: string | null;
  repo_url?: string | null;
}

export interface LegacyRepoClaimResponse {
  repo_id: string;
  repo_url: string;
  source_mode: string;
  display_name: string;
  files_processed: number;
  total_chunks: number;
  indexed_chunks: number;
  language_counts: Record<string, number>;
  indexing_status: string;
  claimed_at: string;
}

// ---------------------------------------------------------------------------
// Saved Projects & Persistent Chat History (Phase 3)
// ---------------------------------------------------------------------------

export interface SavedProject {
  id: string;
  repo_id: string;
  repo_url: string;
  source_mode: string;
  display_name: string;
  total_files_discovered: number;
  supported_files: number;
  ignored_files: number;
  files_processed: number;
  total_chunks: number;
  indexed_chunks: number;
  language_counts: Record<string, number>;
  indexing_status: string;
  chat_sessions_count: number;
  created_at: string;
  updated_at: string;
}

export interface SavedProjectListResponse {
  projects: SavedProject[];
  total: number;
}

export interface ProjectDeleteResponse {
  deleted: boolean;
  repo_id: string;
  deleted_vectors: number;
  deleted_chat_sessions: number;
  message: string;
}

export interface ChatSession {
  id: string;
  repo_id: string;
  title: string;
  message_count: number;
  last_message_preview?: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChatSessionListResponse {
  sessions: ChatSession[];
  total: number;
}

export interface ChatSessionMessage {
  id: string;
  session_id: string;
  role: 'user' | 'assistant';
  content: string;
  citations: Citation[];
  search_mode?: SearchMode | null;
  retrieved_chunks_count?: number | null;
  distinct_files_count?: number | null;
  retrieval_passes?: number | null;
  evidence_scope?: EvidenceScope | null;
  query_intent?: string | null;
  is_error: boolean;
  created_at: string;
}

export interface ChatSessionDetailResponse {
  session: ChatSession;
  messages: ChatSessionMessage[];
}

export interface ChatSessionDeleteResponse {
  deleted: boolean;
  session_id: string;
}
