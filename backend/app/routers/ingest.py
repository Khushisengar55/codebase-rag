"""API router for repository ingestion and real-time progress tracking."""

import logging
import re
import shutil

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas import (
    CodeReviewRequest,
    CodeReviewResponse,
    EvalRunRequest,
    EvalRunResponse,
    EvalTelemetryMetricsResponse,
    ImpactAnalysisRequest,
    ImpactAnalysisResponse,
    IngestRequest,
    IngestionStatusResponse,
    IngestionSummary,
    ProjectOverviewResponse,
    RepoAnalyticsResponse,
    RepoGraphResponse,
    UploadBatchResponse,
    UploadSessionCreateRequest,
    UploadSessionFinalizeRequest,
    UploadSessionResponse,
)
from app.services.analytics import compute_repository_analytics
from app.services.code_review import run_code_review
from app.services.dependency_graph import build_dependency_graph
from app.services.evaluator import load_telemetry_metrics, run_retrieval_evaluation
from app.services.impact_analysis import analyze_change_impact
from app.services.project_understanding import build_project_understanding
from app.services.rag import sanitize_error_message
from app.services.ingestor import (
    DuplicateIngestionError,
    IngestionCapacityError,
    cancel_ingestion,
    get_ingestion_status,
    schedule_ingestion,
    schedule_local_upload_ingestion,
    stage_uploaded_directory,
)
from app.services.upload_sessions import (
    cancel_upload_session,
    create_upload_session,
    finalize_upload_session,
    get_upload_session,
    stage_upload_batch,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["ingestion"])


def _safe_http_500_detail(raw_err: str, fallback: str) -> str:
    """Redact credentials and strip structured internal blobs from HTTP 500 details."""
    sanitized = sanitize_error_message(raw_err)
    sanitized = re.sub(r"\{.*?\}", "", sanitized).strip()
    sanitized = re.sub(r"\s+", " ", sanitized).rstrip(": ").strip()
    if not sanitized or sanitized.lower() in ("groq generation call failed", "generation call failed"):
        return fallback
    return sanitized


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
    except IngestionCapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to schedule ingestion: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to schedule ingestion. Please try again later.",
        )


@router.post("/ingest/upload", response_model=IngestionSummary)
def ingest_local_folder(
    files: list[UploadFile] = File(...),
    relative_paths: list[str] | None = Form(default=None),
    folder_name: str | None = Form(default=None),
) -> IngestionSummary:
    """Validate and stage uploaded local folder files, then schedule background indexing."""
    if relative_paths is not None and len(relative_paths) != len(files):
        raise HTTPException(
            status_code=400,
            detail="Mismatch between uploaded files count and relative_paths count.",
        )

    staged_tmp_dir = None
    try:
        upload_items = [
            (
                relative_paths[idx] if relative_paths is not None else (upload.filename or ""),
                upload,
            )
            for idx, upload in enumerate(files)
        ]
        staged_tmp_dir, repo_dir, pre_ignored = stage_uploaded_directory(upload_items)

        resolved_folder = (folder_name or "").strip()
        if not resolved_folder and upload_items:
            first_rel = upload_items[0][0].strip().replace("\\", "/")
            if "/" in first_rel:
                resolved_folder = first_rel.split("/", 1)[0]

        summary = schedule_local_upload_ingestion(
            tmp_dir=staged_tmp_dir,
            repo_dir=repo_dir,
            folder_name=resolved_folder or "local-folder",
            pre_ignored_count=pre_ignored,
            auto_index=True,
        )
        staged_tmp_dir = None  # ownership transferred to background worker
        return summary
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DuplicateIngestionError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except IngestionCapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to schedule local folder upload: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to schedule local folder ingestion. Please try again later.",
        )
    finally:
        if staged_tmp_dir is not None:
            shutil.rmtree(staged_tmp_dir, ignore_errors=True)
        for upload in files:
            try:
                upload.file.close()
            except Exception:
                pass


@router.post("/ingest/upload/sessions", response_model=UploadSessionResponse)
def create_upload_session_endpoint(request: UploadSessionCreateRequest) -> UploadSessionResponse:
    """Allocate a resumable batched folder upload session with preflight disk & limit checks."""
    try:
        return create_upload_session(
            folder_name=request.folder_name,
            total_files=request.total_files,
            total_bytes=request.total_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except IngestionCapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to create upload session: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to create upload session. Please try again later.",
        )


@router.get("/ingest/upload/sessions/{session_id}", response_model=UploadSessionResponse)
def get_upload_session_endpoint(session_id: str) -> UploadSessionResponse:
    """Inspect status and uploaded counts for a batched upload session."""
    snap = get_upload_session(session_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Upload session '{session_id}' not found.")
    return snap


@router.delete("/ingest/upload/sessions/{session_id}")
def delete_upload_session_endpoint(session_id: str) -> dict[str, bool]:
    """Cancel a batched upload session and clean up any staged temporary files."""
    cancelled = cancel_upload_session(session_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail=f"Upload session '{session_id}' not found.")
    return {"cancelled": True}


@router.post("/ingest/upload/batch", response_model=UploadBatchResponse)
def upload_folder_batch_endpoint(
    session_id: str = Form(...),
    batch_index: int = Form(...),
    files: list[UploadFile] = File(...),
    relative_paths: list[str] | None = Form(default=None),
) -> UploadBatchResponse:
    """Validate and transactionally stream a single file batch onto disk for *session_id*."""
    if relative_paths is not None and len(relative_paths) != len(files):
        raise HTTPException(
            status_code=400,
            detail="Mismatch between uploaded files count and relative_paths count.",
        )
    try:
        upload_items = [
            (
                relative_paths[idx] if relative_paths is not None else (upload.filename or ""),
                upload,
            )
            for idx, upload in enumerate(files)
        ]
        return stage_upload_batch(
            session_id=session_id,
            batch_index=batch_index,
            upload_items=upload_items,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to stage upload batch (session=%s): %s", session_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to process upload batch. Please try again later.",
        )
    finally:
        for upload in files:
            try:
                upload.file.close()
            except Exception:
                pass


@router.post("/ingest/upload/finalize", response_model=IngestionSummary)
def finalize_upload_session_endpoint(request: UploadSessionFinalizeRequest) -> IngestionSummary:
    """Finalize a batched upload session and schedule background repository indexing."""
    try:
        return finalize_upload_session(request.session_id, auto_index=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except IngestionCapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to finalize upload session '%s': %s", request.session_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to finalize folder upload. Please try again later.",
        )


@router.get("/ingest/{repo_id}/status", response_model=IngestionStatusResponse)
def ingest_status(repo_id: str) -> IngestionStatusResponse:
    """Return real-time stage and percentage progress for an ingestion job."""
    status = get_ingestion_status(repo_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Ingestion job '{repo_id}' not found.")
    return status


@router.post("/ingest/{repo_id}/cancel")
def cancel_ingest_endpoint(repo_id: str) -> dict[str, bool]:
    """Cancel an active queued or running background ingestion job."""
    cancelled = cancel_ingestion(repo_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail=f"Active ingestion job '{repo_id}' not found.")
    return {"cancelled": True}


@router.get("/repos/{repo_id}/analytics", response_model=RepoAnalyticsResponse)
def get_repo_analytics(repo_id: str) -> RepoAnalyticsResponse:
    """Compute and return structural analytics for an indexed repository."""
    try:
        return compute_repository_analytics(repo_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to compute analytics for repo_id=%s: %s", repo_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to compute repository analytics. Please try again later.",
        )


@router.get("/repos/{repo_id}/graph", response_model=RepoGraphResponse)
def get_repo_graph(repo_id: str) -> RepoGraphResponse:
    """Build and return the static file dependency graph for an indexed repository."""
    try:
        return build_dependency_graph(repo_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to build dependency graph for repo_id=%s: %s", repo_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to build dependency graph. Please try again later.",
        )


@router.get("/repos/{repo_id}/overview", response_model=ProjectOverviewResponse)
def get_repo_overview(repo_id: str, refresh: bool = False) -> ProjectOverviewResponse:
    """Build or return cached repository inventory and hierarchical project overview."""
    try:
        return build_project_understanding(repo_id, force_refresh=refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to build project overview for repo_id=%s: %s", repo_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to build project overview. Please try again later.",
        )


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
        logger.exception("Failed to analyze change impact for repo_id=%s: %s", request.repo_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to analyze change impact. Please try again later.",
        )


@router.get("/eval/metrics", response_model=EvalTelemetryMetricsResponse)
def get_eval_metrics(repo_id: str | None = None) -> EvalTelemetryMetricsResponse:
    """Return aggregated runtime RAG telemetry metrics (latency, citation coverage, insufficient evidence)."""
    try:
        return load_telemetry_metrics(repo_id=repo_id)
    except Exception as exc:
        logger.exception("Failed to load evaluation metrics: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to load evaluation metrics. Please try again later.",
        )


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
        logger.exception("Failed to run evaluation for repo_id=%s: %s", request.repo_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to run evaluation. Please try again later.",
        )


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
        logger.error("Code review generation error for repo_id=%s: %s", request.repo_id, sanitize_error_message(raw_err))
        lower_err = raw_err.lower()
        if any(m in lower_err for m in ("504", "deadline_exceeded", "timed out", "timeout")):
            raise HTTPException(status_code=504, detail="Code review generation timed out. Please try again.")
        if any(m in lower_err for m in ("503", "unavailable", "high demand", "overloaded")):
            raise HTTPException(status_code=503, detail="The AI model is currently unavailable or overloaded. Please try again.")
        if any(m in lower_err for m in ("429", "resource_exhausted", "quota", "rate limit")):
            raise HTTPException(status_code=429, detail="API rate limit or quota exceeded. Please wait before retrying.")
        raise HTTPException(
            status_code=500,
            detail=_safe_http_500_detail(raw_err, "Failed to run code review. Please try again later."),
        )
    except Exception as exc:
        logger.exception("Unexpected error in code review endpoint for repo_id=%s: %s", request.repo_id, sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="Failed to run code review. Please try again later.",
        )
