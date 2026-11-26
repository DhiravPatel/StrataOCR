"""StrataOCR Python SDK. See :mod:`strataocr.sdk.client` and docs/api/README.md."""

from strataocr.sdk.client import (
    AuthenticationError,
    Capabilities,
    ConflictError,
    Document,
    Health,
    Job,
    JobFailedError,
    ModelFamily,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    ServerError,
    StrataOCRClient,
    StrataOCRError,
    TimeoutError,  # noqa: A004
    ValidationError,
)

__all__ = [
    "AuthenticationError", "Capabilities", "ConflictError", "Document", "Health", "Job", "JobFailedError",
    "ModelFamily", "NotFoundError", "PermissionDeniedError", "RateLimitError", "ServerError", "StrataOCRClient",
    "StrataOCRError", "TimeoutError", "ValidationError",
]
