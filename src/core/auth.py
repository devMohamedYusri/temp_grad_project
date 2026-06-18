"""
API Key authentication for the Multi-Search & Design API.

On first startup, if no API_KEY is set in the environment, one is
auto-generated, appended to the project's .env file, and logged prominently.
Subsequent startups read the key from the .env file via pydantic-settings.

Mobile clients must send the key in every request:
    X-API-Key: <your-key>

Requests from 127.0.0.1 / ::1 bypass the check when
DEV_BYPASS_LOCALHOST_AUTH=true (default) so the local Streamlit test UI
keeps working without any configuration.
"""

import secrets
import logging
from pathlib import Path
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger("multi_search.auth")

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Project .env file location  (same resolution used by pydantic-settings)
_ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"

_LOCALHOST_ADDRESSES = {"127.0.0.1", "::1", "localhost"}


def _generate_and_persist_key() -> str:
    """Generate a secure random API key and append it to .env."""
    key = secrets.token_urlsafe(32)
    with open(_ENV_FILE, "a") as f:
        f.write(f"\n# Auto-generated API key — keep this secret\nAPI_KEY={key}\n")
    return key


def load_or_create_api_key() -> str:
    """
    Called once at startup.
    Returns the current API key, creating and persisting one if necessary.
    """
    # Import here to avoid circular import at module load time
    from src.core.config import settings

    if settings.api_key:
        logger.info("API key loaded from environment.")
        return settings.api_key

    # No key set — generate one
    logger.warning("No API_KEY found. Auto-generating and saving to .env …")
    key = _generate_and_persist_key()

    # Also update the in-memory settings object so validation works immediately
    # without needing a server restart.
    object.__setattr__(settings, "api_key", key)

    border = "=" * 60
    logger.info("\n%s\n  AUTO-GENERATED API KEY\n  %s\n%s", border, key, border)
    return key


# Module-level storage — populated during lifespan startup
_active_api_key: Optional[str] = None


def set_active_key(key: str) -> None:
    global _active_api_key
    _active_api_key = key


def _is_localhost(request: Request) -> bool:
    """True if the request comes from the loopback interface."""
    client = request.client
    if client is None:
        return False
    host = client.host
    return host in _LOCALHOST_ADDRESSES


async def verify_api_key(
    request: Request,
    api_key_header: Optional[str] = Depends(_API_KEY_HEADER),
) -> None:
    """
    FastAPI dependency that enforces API key authentication.

    Skips the check when:
      - DEV_BYPASS_LOCALHOST_AUTH=true AND the request is from localhost
    """
    from src.core.config import settings

    if settings.dev_bypass_localhost_auth and _is_localhost(request):
        return  # Dev bypass — local Streamlit test UI passes through

    if not _active_api_key:
        # Should not happen after startup, but handle gracefully
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication not initialised. Server is starting up.",
        )

    if api_key_header != _active_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Provide it via the X-API-Key header.",
        )
