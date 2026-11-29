from __future__ import annotations

import os
from typing import List, Optional, Set
from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.utils.config_loader import load_config

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class APIKeyValidator:
    """
    Validates API keys passed in request headers (X-API-Key or Authorization: Bearer).
    Can be dynamically toggled via config.yaml or environment variables.
    """

    def __init__(
        self,
        valid_keys: Optional[List[str]] = None,
        enabled: bool = False,
        exempt_paths: Optional[Set[str]] = None,
    ):
        self.enabled = enabled
        self.valid_keys: Set[str] = set(valid_keys or [])
        self.exempt_paths: Set[str] = exempt_paths or {
            "/",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/favicon.ico",
            "/health",
            "/healthz",
        }

    @classmethod
    def from_config(cls) -> "APIKeyValidator":
        """Factory method to load configuration from config.yaml or environment."""
        try:
            cfg = load_config().get("api_key_auth", {})
            enabled_env = os.getenv("API_KEY_AUTH_ENABLED")
            if enabled_env is not None:
                enabled = enabled_env.lower() in ("true", "1", "yes")
            else:
                enabled = bool(cfg.get("enabled", False))

            keys_env = os.getenv("API_KEYS")
            if keys_env:
                keys = [k.strip() for k in keys_env.split(",") if k.strip()]
            else:
                keys = list(cfg.get("keys", []))

            return cls(valid_keys=keys, enabled=enabled)
        except Exception as e:
            log.warning("Could not load api_key_auth config; auth disabled", error=str(e))
            return cls(enabled=False)

    def is_exempt(self, path: str) -> bool:
        """Check if a path is exempt from authentication."""
        if path in self.exempt_paths:
            return True
        if path.startswith("/static/"):
            return True
        return False

    def validate_key(self, raw_key: Optional[str]) -> bool:
        """Verify key validity."""
        if not self.enabled:
            return True
        if not raw_key:
            return False
        return raw_key.strip() in self.valid_keys

    async def verify_request(self, request: Request, header_key: Optional[str] = Security(api_key_header)) -> bool:
        """
        FastAPI dependency / middleware check.
        Inspects X-API-Key header or Authorization: Bearer <key>.
        """
        if not self.enabled or self.is_exempt(request.url.path):
            return True

        # Check X-API-Key
        candidate_key = header_key

        # Fallback to Authorization: Bearer <key>
        if not candidate_key:
            auth_header = request.headers.get("Authorization")
            if auth_header and auth_header.startswith("Bearer "):
                candidate_key = auth_header[7:].strip()

        if not self.validate_key(candidate_key):
            log.warning(
                "Unauthorized API access attempt",
                path=request.url.path,
                client=request.client.host if request.client else "unknown",
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API Key. Provide a valid 'X-API-Key' or 'Authorization: Bearer <key>' header.",
                headers={"WWW-Authenticate": "ApiKey"},
            )

        return True
