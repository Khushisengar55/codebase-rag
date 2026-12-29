"""API router for user-owned Saved Projects management."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.schemas import ProjectDeleteResponse, SavedProjectItem, SavedProjectListResponse, UserResponse
from app.services.auth import get_current_user
from app.services.workspace_store import (
    delete_user_project,
    get_user_project,
    list_user_projects,
)

router = APIRouter(prefix="/api", tags=["projects"])


@router.get("/projects", response_model=SavedProjectListResponse)
def list_projects_endpoint(
    current_user: UserResponse = Depends(get_current_user),
) -> SavedProjectListResponse:
    """List all saved repository projects owned by the authenticated user."""
    return list_user_projects(current_user.id)


@router.get("/projects/{repo_id}", response_model=SavedProjectItem)
def get_project_endpoint(
    repo_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> SavedProjectItem:
    """Retrieve metadata and indexing status for an owned saved repository."""
    return get_user_project(repo_id, current_user.id)


@router.delete("/projects/{repo_id}", response_model=ProjectDeleteResponse)
def delete_project_endpoint(
    repo_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> ProjectDeleteResponse:
    """Safely delete an owned repository's ChromaDB vectors, caches, chat history, and project record."""
    return delete_user_project(repo_id, current_user.id)
