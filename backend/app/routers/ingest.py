"""API router for repository ingestion and real-time progress tracking."""

from fastapi import APIRouter, HTTPException

from app.schemas import IngestRequest, IngestionStatusResponse, IngestionSummary
from app.schemas import RepoAnalyticsResponse
from app.services.analytics import compute_repository_analytics
from app.schemas import RepoGraphResponse
from app.services.dependency_graph import build_dependency_graph
from app.schemas import ImpactAnalysisRequest, ImpactAnalysisResponse
from app.schemas import EvalRunRequest, EvalRunResponse, EvalTelemetryMetricsResponse
from app.services.impact_analysis import analyze_change_impact
from app.services.evaluator import load_telemetry_metrics, run_retrieval_evaluation
from app.schemas import CodeReviewRequest, CodeReviewResponse
from app.services.code_review import run_code_review
from app.services.rag import sanitize_error_message
from app.services.ingestor import (
    DuplicateIngestionError,
    get_ingestion_status,
    schedule_ingestion,
)

router = APIRouter(prefix="/api", tags=["ingestion"])


@router.post("/ingest", response_model=IngestionSummary)
def ingest_repo(request: IngestRequest) -> IngestionSummary:
    """Validate a public GitHub URL and schedule background ingestion + indexing.

    Returns quickly with a `repo_id` that can be polled via
    `GET /api/ingest/{repo_id}/status`.
    """
    try:
        return schedule_ingestion(request.repo_url, auto_index=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DuplicateIngestionError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to schedule ingestion: {exc}")


@router.get("/ingest/{repo_id}/status", response_model=IngestionStatusResponse)
def ingest_status(repo_id: str) -> IngestionStatusResponse:
    """Return real-time stage and percentage progress for an ingestion job."""
    status = get_ingestion_status(repo_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Ingestion job '{repo_id}' not found.")
    return status

@router.get("/repos/{repo_id}/analytics", response_model=RepoAnalyticsResponse)
def get_repo_analytics(repo_id: str) -> RepoAnalyticsResponse:
    """Compute and return structural analytics for an indexed repository."""
    try:
        return compute_repository_analytics(repo_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to compute analytics: {exc}")

@router.get("/repos/{repo_id}/graph", response_model=RepoGraphResponse)
def get_repo_graph(repo_id: str) -> RepoGraphResponse:
    """Build and return the static file dependency graph for an indexed repository."""
    try:
        return build_dependency_graph(repo_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to build dependency graph: {exc}")

@router.post("/analyze/impact", response_model=ImpactAnalysisResponse)
def analyze_impact_endpoint(request: ImpactAnalysisRequest) -> ImpactAnalysisResponse:
    """Analyze direct and indirect downstream impact of changing repository files."""
    try:
        return analyze_change_impact(
            repo_id=request.repo_id,
            changed_files=request.changed_files,
            changed_symbols=request.changed_symbols,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to analyze change impact: {exc}")

@router.get("/eval/metrics", response_model=EvalTelemetryMetricsResponse)
def get_eval_metrics(repo_id: str | None = None) -> EvalTelemetryMetricsResponse:
    """Return aggregated runtime RAG telemetry metrics (latency, citation coverage, insufficient evidence)."""
    try:
        return load_telemetry_metrics(repo_id=repo_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load evaluation metrics: {exc}")


@router.post("/eval/run", response_model=EvalRunResponse)
def run_eval_endpoint(request: EvalRunRequest) -> EvalRunResponse:
    """Execute retrieval evaluation (Precision@K, Recall@K, MRR) against a labeled dataset."""
    try:
        return run_retrieval_evaluation(
            repo_id=request.repo_id,
            dataset=request.dataset,
            top_k=request.top_k,
            search_mode=request.search_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run evaluation: {exc}")

@router.post("/analyze/review", response_model=CodeReviewResponse)
def analyze_review_endpoint(request: CodeReviewRequest) -> CodeReviewResponse:
    """Perform an evidence-backed AI code review over indexed repository code."""
    try:
        return run_code_review(
            repo_id=request.repo_id,
            file_path=request.file_path,
            categories=request.categories,
            max_findings=request.max_findings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raw_err = str(exc)
        lower_err = raw_err.lower()
        if any(m in lower_err for m in ("504", "deadline_exceeded", "timed out", "timeout")):
            raise HTTPException(status_code=504, detail="Code review generation timed out. Please try again.")
        if any(m in lower_err for m in ("503", "unavailable", "high demand", "overloaded")):
            raise HTTPException(status_code=503, detail="The AI model is currently unavailable or overloaded. Please try again.")
        if any(m in lower_err for m in ("429", "resource_exhausted", "quota", "rate limit")):
            raise HTTPException(status_code=429, detail="API rate limit or quota exceeded. Please wait before retrying.")
        raise HTTPException(status_code=500, detail=sanitize_error_message(raw_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run code review: {sanitize_error_message(exc)}")
