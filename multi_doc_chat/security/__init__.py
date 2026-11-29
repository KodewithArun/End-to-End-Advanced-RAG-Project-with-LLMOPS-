"""
Security guardrails package for document analysis and indirect prompt injection defense.
"""

from multi_doc_chat.security.guardrails import (
    DocumentSecurityAudit,
    scan_text_security,
    audit_and_sanitize_documents,
)
from multi_doc_chat.security.rate_limiter import (
    SlidingWindowRateLimiter,
    RateLimitResult,
)
from multi_doc_chat.security.auth import (
    APIKeyValidator,
)

__all__ = [
    "DocumentSecurityAudit",
    "scan_text_security",
    "audit_and_sanitize_documents",
    "SlidingWindowRateLimiter",
    "RateLimitResult",
    "APIKeyValidator",
]
