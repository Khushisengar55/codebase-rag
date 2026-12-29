"""Pydantic models for API request and response schemas."""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator


_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_and_validate_email(value: str) -> str:
    normalized = value.strip().lower()
    if not normalized or not _EMAIL_PATTERN.match(normalized):
        raise ValueError("Please provide a valid email address.")
    return normalized


def _validate_non_blank_password(value: str) -> str:
    if not value or not value.strip():
        raise ValueError("Password cannot be empty or whitespace only.")
    return value


# ---------------------------------------------------------------------------
# Authentication & User schemas
# ---------------------------------------------------------------------------

class SignupRequest(BaseModel):
    """Request body for POST /api/auth/signup."""

    email: str = Field(..., min_length=3, max_length=254, description="Unique user email address.")
    password: str = Field(..., min_length=8, max_length=128, description="Account password (8-128 chars).")
    full_name: str = Field(..., min_length=1, max_length=120, description="User display name.")

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return _normalize_and_validate_email(value)

    @field_validator("full_name")
    @classmethod
    def _validate_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Full name cannot be empty.")
        return cleaned

    @field_validator("password")
    @classmethod
    def _validate_password(cls, value: str) -> str:
        return _validate_non_blank_password(value)


class LoginRequest(BaseModel):
    """Request body for POST /api/auth/login."""

    email: str = Field(..., min_length=3, max_length=254, description="Registered email address.")
    password: str = Field(..., min_length=1, max_length=128, description="Account password.")

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return _normalize_and_validate_email(value)


class ForgotPasswordRequest(BaseModel):
    """Request body for POST /api/auth/forgot-password."""

    email: str = Field(..., min_length=3, max_length=254, description="Registered email address.")

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return _normalize_and_validate_email(value)


class ResetPasswordRequest(BaseModel):
    """Request body for POST /api/auth/reset-password."""

    token: str = Field(..., min_length=1, max_length=512, description="Single-use password reset token.")
    new_password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="New account password (8-128 chars).",
    )

    @field_validator("token")
    @classmethod
    def _validate_token(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Reset token must not be empty.")
        return cleaned

    @field_validator("new_password")
    @classmethod
    def _validate_new_password(cls, value: str) -> str:
        return _validate_non_blank_password(value)


class MessageResponse(BaseModel):
    """Generic status message response."""

    message: str


class UserResponse(BaseModel):
    """Public representation of an authenticated user (never includes password hash)."""

    id: str
    email: str
    full_name: str
    bio: str = ""
    is_active: bool = True
    created_at: str
    updated_at: str


class AuthTokenResponse(BaseModel):
    """JWT access token response returned on signup and login."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(..., description="Token lifetime in seconds.")
    user: UserResponse


class LegacyRepoClaimRequest(BaseModel):
    """Optional metadata overrides when claiming an unowned legacy ChromaDB repository."""

    display_name: str | None = Field(
        default=None,
        max_length=200,
        description="Optional friendly repository display name.",
    )
    repo_url: str | None = Field(
        default=None,
        max_length=500,
        description="Optional repository URL label.",
    )


class LegacyRepoClaimResponse(BaseModel):
    """Ownership and verified ChromaDB metadata returned after claiming a legacy repository."""

    repo_id: str
    repo_url: str
    source_mode: str
    display_name: str
    files_processed: int = 0
    total_chunks: int = 0
    indexed_chunks: int = 0
    language_counts: dict[str, int] = Field(default_factory=dict)
    indexing_status: str = "completed"
    claimed_at: str


# ---------------------------------------------------------------------------
# Ingestion schemas
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    """Request body for POST /api/ingest."""

    repo_url: str = Field(
        ...,
        description="Public GitHub HTTPS repository URL to ingest.",
        examples=["https://github.com/user/repo.git"],
    )


class IngestionSummary(BaseModel):
    """Response body returned after repository ingestion and indexing."""

    repo_id: str = Field(..., description="Unique identifier for this ingestion.")
    repo_url: str = Field(..., description="The ingested repository URL.")
    total_files_discovered: int = Field(0, description="Total files found in the repository.")
    supported_files: int = Field(0, description="Files matching the source-code allowlist.")
    ignored_files: int = Field(0, description="Files skipped (wrong extension, too large, etc.).")
    files_processed: int = Field(0, description="Files successfully read and stored.")
    language_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Count of processed files per detected language.",
    )
    status: str = Field("pending", description="Overall / ingestion status: pending | completed | failed.")
    ingestion_status: str = Field("pending", description="Repository ingestion status: pending | completed | failed.")
    indexing_status: str = Field("skipped", description="Vector indexing status: pending | completed | failed | skipped.")
    total_chunks: int = Field(0, description="Total semantic code chunks generated.")
    indexed_chunks: int = Field(0, description="Total code chunks successfully indexed in ChromaDB.")
    indexing_error: str | None = Field(None, description="Error message if vector indexing failed.")
    error: str | None = Field(None, description="Error message if repository ingestion failed.")


class IngestionStatusResponse(BaseModel):
    """Real-time progress status for a background ingestion job."""

    repo_id: str = Field(..., description="Unique repository/job identifier.")
    repo_url: str = Field(..., description="The repository URL being ingested.")
    current_stage: str = Field(
        "queued",
        description="Current stage: queued | cloning | scanning | parsing | embedding | indexing | summarizing | cancelling | cancelled | completed | failed.",
    )
    status: str = Field(
        "queued",
        description="Job status: queued | running | completed | failed.",
    )
    progress_percentage: float = Field(0.0, ge=0.0, le=100.0, description="Monotonic completion percentage.")
    processed_files: int = Field(0, description="Number of files processed so far.")
    total_files: int = Field(0, description="Total files discovered/to process.")
    processed_chunks: int = Field(0, description="Number of chunks embedded/processed so far.")
    total_chunks: int = Field(0, description="Total code chunks generated.")
    indexed_chunks: int = Field(0, description="Total code chunks persisted in ChromaDB.")
    error_message: str | None = Field(None, description="Error message if ingestion or indexing failed.")
    started_at: str | None = Field(None, description="UTC ISO-8601 timestamp when job was scheduled.")
    completed_at: str | None = Field(None, description="UTC ISO-8601 timestamp when job finished.")
    summary: IngestionSummary | None = Field(None, description="Final summary once completed.")


class UploadSessionCreateRequest(BaseModel):
    """Request body for POST /api/ingest/upload/sessions."""

    folder_name: str | None = Field(None, description="Display name of the local project folder.")
    total_files: int = Field(..., ge=1, description="Total eligible files planned for upload.")
    total_bytes: int = Field(..., ge=0, description="Total size in bytes of eligible upload files.")


class UploadSessionResponse(BaseModel):
    """State snapshot for a resumable batched folder upload session."""

    session_id: str
    folder_name: str
    repo_id: str | None = None
    status: Literal["open", "finalized", "cancelled", "failed"] = "open"
    recoverable: bool = True
    recovery_status: Literal["recoverable", "non_recoverable"] = "recoverable"
    error_message: str | None = None
    expected_total_files: int
    expected_total_bytes: int
    uploaded_files_count: int = 0
    staged_files_count: int = 0
    ignored_files_count: int = 0
    uploaded_bytes: int = 0
    completed_batches: list[int] = Field(default_factory=list)
    max_batch_files: int
    max_batch_bytes: int
    max_total_files: int
    max_total_bytes: int
    created_at: str
    expires_at: str


class UploadBatchResponse(BaseModel):
    """Response returned after validating and staging a single upload batch."""

    session_id: str
    batch_index: int
    batch_files_received: int
    batch_files_staged: int
    batch_files_ignored: int
    batch_bytes_received: int
    uploaded_files_count: int
    staged_files_count: int
    ignored_files_count: int
    uploaded_bytes: int
    already_committed: bool = False


class UploadSessionFinalizeRequest(BaseModel):
    """Request body for POST /api/ingest/upload/finalize."""

    session_id: str = Field(..., min_length=1, description="Upload session identifier to finalize.")


class ProcessedFile(BaseModel):
    """A single source file extracted during ingestion."""

    file_path: str = Field(..., description="Normalized relative path within the repository.")
    content: str = Field(..., description="Raw source-code content of the file.")
    language: str = Field(..., description="Detected programming language.")
    size_bytes: int = Field(..., description="File size in bytes.")
    start_line: int = Field(1, description="Starting line number (always 1 for full files).")
    end_line: int = Field(..., description="Ending line number.")


# ---------------------------------------------------------------------------
# Chunking and Vector Storage schemas
# ---------------------------------------------------------------------------

class CodeChunk(BaseModel):
    """A semantic chunk of source code with precise location metadata."""

    chunk_id: str = Field(..., description="Unique chunk identifier.")
    repo_id: str = Field(..., description="Associated repository identifier.")
    file_path: str = Field(..., description="Normalized relative path within the repository.")
    language: str = Field(..., description="Programming or markup language.")
    symbol_name: str | None = Field(None, description="Name of the function, class, method, or symbol.")
    symbol_type: str = Field("block", description="Type of symbol: function, async_function, class, method, or block.")
    start_line: int = Field(..., description="1-based starting line number in the source file.")
    end_line: int = Field(..., description="1-based ending line number in the source file.")
    content: str = Field(..., description="Source code text of this chunk.")


class RetrievedChunk(BaseModel):
    """A code chunk retrieved from vector search with similarity distance."""

    chunk_id: str = Field(..., description="Unique chunk identifier.")
    repo_id: str = Field(..., description="Associated repository identifier.")
    file_path: str = Field(..., description="Normalized relative path within the repository.")
    language: str = Field(..., description="Programming or markup language.")
    symbol_name: str | None = Field(None, description="Name of the function, class, method, or symbol.")
    symbol_type: str = Field("block", description="Type of symbol: function, async_function, class, method, or block.")
    start_line: int = Field(..., description="1-based starting line number in the source file.")
    end_line: int = Field(..., description="1-based ending line number in the source file.")
    content: str = Field(..., description="Source code text of this chunk.")
    distance: float | None = Field(None, description="Vector search distance (lower = more similar).")


# ---------------------------------------------------------------------------
# Phase 5 RAG Chat and Citation schemas
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    """A verified source code citation extracted from retrieved context."""

    citation_id: int = Field(..., description="1-based citation index (e.g. 1 for [Source 1]).")
    file_path: str = Field(..., description="Normalized relative path of the source file.")
    start_line: int = Field(..., description="1-based starting line number in source file.")
    end_line: int = Field(..., description="1-based ending line number in source file.")
    symbol_name: str | None = Field(None, description="Name of the function, class, or symbol.")
    symbol_type: str = Field("block", description="Type of symbol: function, class, method, module, block.")
    chunk_id: str = Field(..., description="Unique chunk identifier from ChromaDB.")
    snippet: str = Field(..., description="Source code snippet for this citation.")


class ChatRequest(BaseModel):
    """Request body for POST /api/chat."""

    repo_id: str = Field(..., description="Target repository ID to query.")
    question: str = Field(..., description="Natural language question about the codebase.")
    top_k: int | None = Field(
        None,
        ge=1,
        le=50,
        description="Optional cap on retrieved code chunks; dynamically sized when omitted.",
    )
    search_mode: Literal["hybrid", "semantic"] | None = Field(
        None,
        description="Retrieval mode: 'hybrid' (BM25 + dense RRF) or 'semantic' (dense vector only).",
    )
    session_id: str | None = Field(
        None,
        description="Optional persistent chat session ID to append this conversation turn.",
    )


class ChatResponse(BaseModel):
    """Response body returned from POST /api/chat."""

    answer: str = Field(..., description="Grounded answer to the question.")
    citations: list[Citation] = Field(default_factory=list, description="Verified source code citations.")
    retrieved_chunks_count: int = Field(0, description="Total relevant code chunks used in context.")
    distinct_files_count: int = Field(0, description="Number of distinct source files represented in context.")
    evidence_scope: Literal["project_level", "partial", "insufficient"] = Field(
        "partial",
        description="Scope of supporting evidence: project_level | partial | insufficient.",
    )
    query_intent: str = Field("general", description="Detected query intent driving retrieval.")
    retrieval_passes: int = Field(1, description="Number of controlled retrieval passes executed.")
    context_tokens_used: int = Field(0, description="Approximate token count packed into model context.")
    repo_id: str = Field(..., description="Target repository ID.")
    session_id: str | None = Field(None, description="Persisted PostgreSQL chat session ID when saved.")


# ---------------------------------------------------------------------------
# Project-Level Understanding & Hierarchical Summarization schemas
# ---------------------------------------------------------------------------

class FileSummaryItem(BaseModel):
    """Level-1 summary for an individual source file or file group."""

    file_path: str
    language: str
    role: str
    line_span: tuple[int, int] = (1, 1)
    chunk_count: int = 0
    key_symbols: list[str] = Field(default_factory=list)
    summary: str = ""
    chunk_id: str = ""


class ModuleSummaryItem(BaseModel):
    """Level-2 hierarchical summary aggregated for a logical module or directory."""

    module_path: str
    file_count: int = 0
    languages: list[str] = Field(default_factory=list)
    key_files: list[str] = Field(default_factory=list)
    key_symbols: list[str] = Field(default_factory=list)
    internal_dependencies: list[str] = Field(default_factory=list)
    external_dependencies: list[str] = Field(default_factory=list)
    summary: str = ""
    citations: list[Citation] = Field(default_factory=list)


class ProjectInventory(BaseModel):
    """Complete verified structural inventory for an indexed repository."""

    total_eligible_files: int = 0
    total_chunks: int = 0
    directory_tree: list[str] = Field(default_factory=list)
    languages: dict[str, int] = Field(default_factory=dict)
    file_extensions: dict[str, int] = Field(default_factory=dict)
    main_modules: list[str] = Field(default_factory=list)
    important_symbols: list[str] = Field(default_factory=list)
    dependency_manifests: list[str] = Field(default_factory=list)
    config_files: list[str] = Field(default_factory=list)
    documentation_files: list[str] = Field(default_factory=list)
    entry_points: list[str] = Field(default_factory=list)
    internal_dependency_edges: int = 0
    external_packages: list[str] = Field(default_factory=list)


class ProjectOverviewResponse(BaseModel):
    """Level-3 repository-isolated whole-project understanding & hierarchical summary."""

    repository_id: str
    repo_fingerprint: str = ""
    generated_at: str = ""
    summarization_mode: Literal["hierarchical_llm", "hierarchical_structural"] = "hierarchical_structural"
    project_purpose: str = ""
    architecture_overview: str = ""
    frontend_technologies: list[str] = Field(default_factory=list)
    backend_technologies: list[str] = Field(default_factory=list)
    database_technologies: list[str] = Field(default_factory=list)
    api_structure: list[str] = Field(default_factory=list)
    important_workflows: list[str] = Field(default_factory=list)
    inventory: ProjectInventory = Field(default_factory=ProjectInventory)
    module_summaries: list[ModuleSummaryItem] = Field(default_factory=list)
    file_summaries: list[FileSummaryItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Repository Analytics schemas
# ---------------------------------------------------------------------------

class RepoAnalyticsSummary(BaseModel):
    """High-level structural metrics for an indexed repository."""

    total_indexed_chunks: int = Field(0, description="Total deduplicated indexed chunks in ChromaDB.")
    unique_files: int = Field(0, description="Unique file paths represented in indexed chunks.")
    average_chunks_per_file: float = Field(0.0, description="Average indexed chunks per unique file.")
    total_indexed_lines: int | None = Field(
        None,
        description="Total unique indexed line span (merged intervals per file), or None if unreliable.",
    )


class FileChunkMetric(BaseModel):
    """Chunk and line-span metrics for a single file."""

    file_path: str
    language: str
    chunk_count: int
    indexed_lines: int | None = None


class SymbolCounts(BaseModel):
    """Deduplicated symbol counts where symbol metadata is available."""

    functions: int = 0
    classes: int = 0
    methods: int = 0
    blocks: int = 0


class NotebookStatistics(BaseModel):
    """Breakdown of Jupyter Notebook vs. source-code files and chunks."""

    notebook_files: int = 0
    notebook_chunks: int = 0
    source_files: int = 0
    source_chunks: int = 0
    notebook_code_cells: int = 0
    notebook_markdown_cells: int = 0


class RepoAnalyticsResponse(BaseModel):
    """Response body for GET /api/repos/{repo_id}/analytics."""

    repository_id: str
    summary: RepoAnalyticsSummary
    language_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Indexed chunk count per detected language.",
    )
    language_file_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Unique file count per detected language.",
    )
    file_type_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Unique file count per file extension.",
    )
    symbol_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Indexed chunk count per symbol_type.",
    )
    symbol_counts: SymbolCounts = Field(default_factory=SymbolCounts)
    top_files: list[FileChunkMetric] = Field(default_factory=list)
    notebook_statistics: NotebookStatistics = Field(default_factory=NotebookStatistics)
    available_metrics: list[str] = Field(default_factory=list)
    missing_metrics: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Dependency Graph schemas
# ---------------------------------------------------------------------------

class GraphNode(BaseModel):
    """A file or external module node in the repository dependency graph."""

    id: str
    label: str
    node_type: Literal["file", "external"]
    file_path: str | None = None
    language: str | None = None
    in_degree: int = 0
    out_degree: int = 0
    internal_dependency_count: int = 0
    external_dependency_count: int = 0


class GraphEdge(BaseModel):
    """A directed import dependency edge between two nodes."""

    source: str
    target: str
    edge_type: Literal["internal", "external"]
    import_statements: list[str] = Field(default_factory=list)


class UnresolvedImport(BaseModel):
    """An internal/relative import that could not be matched to an indexed file."""

    source_file: str
    specifier: str
    reason: str


class GraphSummary(BaseModel):
    """High-level summary metrics for the repository dependency graph."""

    total_files: int = 0
    total_nodes: int = 0
    internal_nodes: int = 0
    external_nodes: int = 0
    total_edges: int = 0
    internal_dependencies: int = 0
    external_dependencies: int = 0
    circular_dependency_count: int = 0
    unresolved_import_count: int = 0


class RepoGraphResponse(BaseModel):
    """Response body for GET /api/repos/{repo_id}/graph."""

    repository_id: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    summary: GraphSummary = Field(default_factory=GraphSummary)
    circular_dependencies: list[list[str]] = Field(default_factory=list)
    unresolved_imports: list[UnresolvedImport] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Change Impact Analysis schemas
# ---------------------------------------------------------------------------

class ImpactAnalysisRequest(BaseModel):
    """Request body for POST /api/analyze/impact."""

    repo_id: str = Field(..., description="Target repository ID.")
    changed_files: list[str] = Field(
        ...,
        min_length=1,
        description="Relative file paths modified or proposed for change.",
    )
    changed_symbols: list[str] | None = Field(
        None,
        description="Optional symbol names (functions, classes, methods) modified.",
    )


class ImpactedFileItem(BaseModel):
    """A single file affected by the proposed change."""

    file_path: str
    depth: int
    dependency_path: list[str] = Field(default_factory=list)
    matched_symbols: list[str] = Field(default_factory=list)
    evidence_type: Literal["confirmed_dependency", "confirmed_dependency_and_symbol"] = "confirmed_dependency"


class ImpactSummary(BaseModel):
    """Explainable summary metrics for change impact analysis."""

    analyzed_files_count: int = 0
    unknown_files_count: int = 0
    direct_count: int = 0
    indirect_count: int = 0
    total_affected_files: int = 0
    affected_tests_count: int = 0
    max_dependency_depth: int = 0
    classification_rationale: str = ""


class ImpactAnalysisResponse(BaseModel):
    """Response body for POST /api/analyze/impact."""

    repository_id: str
    analyzed_files: list[str] = Field(default_factory=list)
    unknown_files: list[str] = Field(default_factory=list)
    directly_affected_files: list[ImpactedFileItem] = Field(default_factory=list)
    indirectly_affected_files: list[ImpactedFileItem] = Field(default_factory=list)
    affected_tests: list[str] = Field(default_factory=list)
    impact_level: Literal["low", "medium", "high"] = "low"
    dependency_paths: dict[str, list[str]] = Field(default_factory=dict)
    potential_semantic_references: list[str] = Field(default_factory=list)
    summary: ImpactSummary = Field(default_factory=ImpactSummary)
    limitations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# RAG Evaluation & Telemetry schemas
# ---------------------------------------------------------------------------

class EvalDatasetItem(BaseModel):
    """A single labeled evaluation query for retrieval benchmarking."""

    query: str = Field(..., min_length=1, description="Natural language or code query.")
    repo_id: str | None = Field(None, description="Optional override repository ID.")
    relevant_files: list[str] = Field(default_factory=list, description="Ground-truth relevant file paths.")
    relevant_chunk_ids: list[str] = Field(default_factory=list, description="Ground-truth relevant chunk IDs.")
    expected_symbols: list[str] = Field(default_factory=list, description="Optional expected symbol names.")


class EvalRunRequest(BaseModel):
    """Request body for POST /api/eval/run."""

    repo_id: str = Field(..., min_length=1, description="Default target repository ID.")
    dataset: list[EvalDatasetItem] = Field(..., description="Evaluation examples to execute.")
    top_k: int = Field(5, ge=1, le=20, description="Top-K chunks to retrieve per query.")
    search_mode: Literal["hybrid", "semantic"] = Field(
        "hybrid",
        description="Retrieval mode to evaluate.",
    )


class EvalItemResult(BaseModel):
    """Per-query evaluation result."""

    query: str
    repo_id: str
    has_ground_truth: bool
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    symbol_hit: bool | None = None
    retrieval_latency_ms: float = 0.0
    retrieved_count: int = 0
    retrieved_files: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)


class EvalRetrievalSummary(BaseModel):
    """Aggregated retrieval metrics over ground-truth labeled examples."""

    total_examples: int = 0
    evaluated_with_ground_truth: int = 0
    missing_ground_truth_count: int = 0
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    mrr: float | None = None
    symbol_hit_rate: float | None = None
    avg_retrieval_latency_ms: float = 0.0
    zero_hit_count: int = 0


class EvalRunResponse(BaseModel):
    """Response body for POST /api/eval/run."""

    repository_id: str
    search_mode: str
    top_k: int
    summary: EvalRetrievalSummary
    results: list[EvalItemResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class EvalTelemetryMetricsResponse(BaseModel):
    """Response body for GET /api/eval/metrics."""

    repository_id: str | None = None
    total_queries: int = 0
    avg_retrieval_latency_ms: float = 0.0
    avg_total_latency_ms: float = 0.0
    avg_citation_coverage: float = 0.0
    cited_answer_rate: float = 0.0
    insufficient_evidence_rate: float = 0.0
    search_mode_breakdown: dict[str, int] = Field(default_factory=dict)
    recent_records: list[dict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# AI Code Review schemas
# ---------------------------------------------------------------------------

ReviewCategory = Literal[
    "security_vulnerabilities",
    "potential_bugs",
    "performance_issues",
    "code_quality_and_maintainability",
    "complexity_and_anti_patterns",
    "data_and_error_handling",
]

ReviewSeverity = Literal["critical", "high", "medium", "low", "informational"]
ReviewConfidence = Literal["confirmed", "likely", "potential"]


class CodeReviewRequest(BaseModel):
    """Request body for POST /api/analyze/review."""

    repo_id: str = Field(..., min_length=1, description="Target repository ID.")
    file_path: str | None = Field(
        None,
        description="Optional specific relative file path to review.",
    )
    categories: list[ReviewCategory] | None = Field(
        None,
        description="Optional list of review categories to focus on.",
    )
    max_findings: int = Field(
        10,
        ge=1,
        le=25,
        description="Maximum number of findings to return.",
    )


class CodeReviewFinding(BaseModel):
    """A single evidence-backed code review finding."""

    finding_id: str
    category: ReviewCategory
    severity: ReviewSeverity
    title: str
    description: str
    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    code_evidence: str
    explanation: str
    recommended_remediation: str
    confidence: ReviewConfidence = "potential"
    citation: Citation


class CodeReviewResponse(BaseModel):
    """Response body for POST /api/analyze/review."""

    repository_id: str
    review_scope: Literal["full_repository", "partial_repository", "file", "partial_file", "empty"]
    analyzed_files: list[str] = Field(default_factory=list)
    findings: list[CodeReviewFinding] = Field(default_factory=list)
    severity_summary: dict[str, int] = Field(default_factory=dict)
    category_summary: dict[str, int] = Field(default_factory=dict)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, str | int | float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Saved Projects & Persistent Chat History schemas
# ---------------------------------------------------------------------------


class SavedProjectItem(BaseModel):
    """Persistent user-owned repository project record."""

    id: str
    repo_id: str
    repo_url: str
    source_mode: str = "github"
    display_name: str = ""
    total_files_discovered: int = 0
    supported_files: int = 0
    ignored_files: int = 0
    files_processed: int = 0
    total_chunks: int = 0
    indexed_chunks: int = 0
    language_counts: dict[str, int] = Field(default_factory=dict)
    indexing_status: str = "pending"
    chat_sessions_count: int = 0
    created_at: str
    updated_at: str


class SavedProjectListResponse(BaseModel):
    """Response body for GET /api/projects."""

    projects: list[SavedProjectItem] = Field(default_factory=list)
    total: int = 0


class ProjectDeleteResponse(BaseModel):
    """Response body for DELETE /api/projects/{repo_id}."""

    deleted: bool
    repo_id: str
    deleted_vectors: int = 0
    deleted_chat_sessions: int = 0
    message: str


class ChatSessionCreateRequest(BaseModel):
    """Request body for POST /api/repos/{repo_id}/chat/sessions."""

    title: str | None = Field(
        None,
        max_length=255,
        description="Optional conversation title (defaults to 'New Conversation').",
    )

    @field_validator("title")
    @classmethod
    def _clean_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatSessionRenameRequest(BaseModel):
    """Request body for PATCH /api/chat/sessions/{session_id}."""

    title: str = Field(..., min_length=1, max_length=255, description="Updated conversation title.")

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Session title cannot be empty.")
        return cleaned


class ChatSessionItem(BaseModel):
    """Summary item for a persistent user chat session."""

    id: str
    repo_id: str
    title: str
    message_count: int = 0
    last_message_preview: str | None = None
    created_at: str
    updated_at: str


class ChatSessionListResponse(BaseModel):
    """Response body for GET /api/repos/{repo_id}/chat/sessions."""

    sessions: list[ChatSessionItem] = Field(default_factory=list)
    total: int = 0


class ChatMessageItem(BaseModel):
    """Persistent message turn belonging to a chat session."""

    id: str
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    search_mode: Literal["hybrid", "semantic"] | None = None
    retrieved_chunks_count: int | None = None
    distinct_files_count: int | None = None
    retrieval_passes: int | None = None
    evidence_scope: Literal["project_level", "partial", "insufficient"] | None = None
    query_intent: str | None = None
    is_error: bool = False
    created_at: str


class ChatSessionDetailResponse(BaseModel):
    """Response body for GET /api/chat/sessions/{session_id}."""

    session: ChatSessionItem
    messages: list[ChatMessageItem] = Field(default_factory=list)


class ChatSessionDeleteResponse(BaseModel):
    """Response body for DELETE /api/chat/sessions/{session_id}."""

    deleted: bool
    session_id: str

