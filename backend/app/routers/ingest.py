"""API router for repository ingestion and real-time progress tracking."""

from fastapi import APIRouter, HTTPException

from app.schemas import IngestRequest, IngestionStatusResponse, IngestionSummary
from app.schemas import RepoAnalyticsResponse
from app.services.analytics import compute_repository_analytics
from app.schemas import RepoGraphResponse
from app.services.dependency_graph import build_dependency_graph
from app.schemas import ImpactAnalysisRequest, ImpactAnalysisResponse
from app.services.impact_analysis import analyze_change_impact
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
