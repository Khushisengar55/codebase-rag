"""API router for user signup, login, and authenticated session lookup."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas import (
    AuthTokenResponse,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    ResetPasswordRequest,
    SignupRequest,
    UserResponse,
)
from app.services.auth import (
    DuplicateEmailError,
    InactiveAccountError,
    InvalidCredentialsError,
    InvalidResetTokenError,
    authenticate_user,
    get_current_user,
    register_user,
    request_password_reset,
    reset_password_with_token,
)
from app.services.rag import sanitize_error_message

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["auth"])

_FORGOT_PASSWORD_NEUTRAL_MESSAGE = (
    "If an account exists for this email address, password reset instructions have been sent."
)


@router.post("/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def signup_endpoint(request: SignupRequest) -> AuthTokenResponse:
    """Register a new user account and issue a signed JWT access token."""
    try:
        user, token, expires_in = register_user(
            email=request.email,
            password=request.password,
            full_name=request.full_name,
        )
        return AuthTokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=expires_in,
            user=user,
        )
    except DuplicateEmailError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during user signup: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to register user account. Please try again later.",
        )


@router.post("/login", response_model=AuthTokenResponse)
def login_endpoint(request: LoginRequest) -> AuthTokenResponse:
    """Authenticate user credentials and issue a signed JWT access token."""
    try:
        user, token, expires_in = authenticate_user(
            email=request.email,
            password=request.password,
        )
        return AuthTokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=expires_in,
            user=user,
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )
    except InactiveAccountError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during user login: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to authenticate user. Please try again later.",
        )


@router.get("/me", response_model=UserResponse)
def get_me_endpoint(current_user: UserResponse = Depends(get_current_user)) -> UserResponse:
    """Return the currently authenticated user profile."""
    return current_user


@router.post("/forgot-password", response_model=MessageResponse)
def forgot_password_endpoint(request: ForgotPasswordRequest) -> MessageResponse:
    """Initiate password reset by creating a hashed single-use token and sending SMTP email."""
    try:
        request_password_reset(email=request.email)
        return MessageResponse(message=_FORGOT_PASSWORD_NEUTRAL_MESSAGE)
    except Exception as exc:
        logger.exception("Unexpected error during forgot-password request: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process password reset request. Please try again later.",
        )


@router.post("/reset-password", response_model=MessageResponse)
def reset_password_endpoint(request: ResetPasswordRequest) -> MessageResponse:
    """Verify a single-use non-expired reset token and update the user's password."""
    try:
        reset_password_with_token(
            raw_token=request.token,
            new_password=request.new_password,
        )
        return MessageResponse(
            message="Your password has been reset successfully. You can now sign in with your new password."
        )
    except InvalidResetTokenError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except InactiveAccountError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during password reset: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reset password. Please try again later.",
        )
