"""JWT authentication and RBAC authorization dependencies."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from evalforge.configuration.settings import get_settings

security_scheme = HTTPBearer(auto_error=False)


def create_access_token(subject: str, role: str = "engineer") -> str:
    """Issue a signed JWT access token."""
    settings = get_settings()
    expire = datetime.now(UTC) + timedelta(minutes=settings.access_token_expire_minutes)
    payload = {"sub": subject, "role": role, "exp": expire}
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and validate a JWT access token."""
    settings = get_settings()
    try:
        return dict(jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm]))
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid authentication token: {exc}",
        ) from exc


def get_current_actor(
    creds: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> dict[str, str]:
    """Return authenticated actor or local dev actor when require_auth is False."""
    settings = get_settings()
    if creds is None:
        if settings.require_auth:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        return {"username": "local-engineer", "role": "admin"}
    payload = decode_access_token(creds.credentials)
    return {"username": str(payload.get("sub", "unknown")), "role": str(payload.get("role", "viewer"))}


def require_roles(*allowed_roles: str) -> Any:
    """FastAPI dependency enforcing RBAC roles on mutation and execution endpoints."""

    def _checker(actor: dict[str, str] = Depends(get_current_actor)) -> dict[str, str]:
        if actor["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{actor['role']}' lacks required permission ({', '.join(allowed_roles)})",
            )
        return actor

    return _checker
