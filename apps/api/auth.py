"""Authenticated JWT identity, salted password hashing, and trusted server-side RBAC."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from evalforge.configuration.settings import get_settings
from evalforge.persistence.database import get_db_session
from evalforge.persistence.models import UserRecord

security_scheme = HTTPBearer(auto_error=False)

_INSECURE_DEFAULT_SECRETS = frozenset(
    {
        "local-dev-only-change-in-production-32bytes-minimum",
        "replace-with-local-dev-secret-at-least-32-chars",
        "secret",
        "changeme",
    }
)


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify plaintext password against stored PBKDF2-HMAC-SHA256 hash in constant time."""
    try:
        scheme, salt, hex_dk = stored_hash.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000
    ).hex()
    return hmac.compare_digest(candidate, hex_dk)


def validate_security_configuration() -> None:
    """Fail closed outside local dev/test if signing key is weak or auth is disabled."""
    settings = get_settings()
    if settings.env in ("staging", "production"):
        if not settings.require_auth:
            raise RuntimeError("EVALFORGE_REQUIRE_AUTH must be true in staging/production")
        if len(settings.secret_key) < 32 or settings.secret_key in _INSECURE_DEFAULT_SECRETS:
            raise RuntimeError("A strong unique EVALFORGE_SECRET_KEY (>=32 chars) is required outside development")


def create_access_token(user_id: str, username: str, role: str) -> str:
    """Issue a signed JWT bound to a verified server-side user record."""
    settings = get_settings()
    expire = datetime.now(UTC) + timedelta(minutes=settings.access_token_expire_minutes)
    payload = {"sub": user_id, "username": username, "role": role, "exp": expire}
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


async def get_current_actor(
    creds: HTTPAuthorizationCredentials | None = Depends(security_scheme),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    """Resolve authenticated actor strictly from trusted server-side DB user record."""
    settings = get_settings()
    if creds is None:
        if settings.require_auth or settings.env in ("staging", "production"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        return {"user_id": "local-dev", "username": "local-engineer", "role": "admin"}

    payload = decode_access_token(creds.credentials)
    user_id = str(payload.get("sub", ""))
    user = await session.get(UserRecord, user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user record not found or inactive",
        )
    # Role is ALWAYS derived from the trusted server-side DB record, never trusted blindly from client
    return {"user_id": user.id, "username": user.username, "role": user.role}


def require_roles(*allowed_roles: str) -> Any:
    """FastAPI dependency enforcing server-side RBAC roles."""

    def _checker(actor: dict[str, str] = Depends(get_current_actor)) -> dict[str, str]:
        if actor["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{actor['role']}' lacks required permission ({', '.join(allowed_roles)})",
            )
        return actor

    return _checker


async def authenticate_user(
    session: AsyncSession, username: str, password: str
) -> UserRecord | None:
    """Verify username and password against stored UserRecord."""
    user = (
        await session.execute(select(UserRecord).where(UserRecord.username == username))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user
