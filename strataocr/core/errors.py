"""Structured StrataOCR errors with stable codes and safe messages."""

from __future__ import annotations


class StrataError(Exception):
    """Base error. ``code`` is stable and safe to expose to API clients."""

    code = "internal_error"
    http_status = 500

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationFailed(StrataError):
    code = "validation_failed"
    http_status = 422


class LicenseRejected(StrataError):
    code = "license_rejected"
    http_status = 422


class ProvenanceError(StrataError):
    code = "provenance_invalid"
    http_status = 422


class IntegrityError(StrataError):
    code = "integrity_check_failed"
    http_status = 422


class ModelUnavailable(StrataError):
    code = "model_unavailable"
    http_status = 503


class InputRejected(StrataError):
    code = "input_rejected"
    http_status = 400


class LimitExceeded(StrataError):
    code = "limit_exceeded"
    http_status = 413


class NotFound(StrataError):
    code = "not_found"
    http_status = 404


class Unauthorized(StrataError):
    code = "unauthorized"
    http_status = 401


class Forbidden(StrataError):
    code = "forbidden"
    http_status = 403


class RateLimited(StrataError):
    code = "rate_limited"
    http_status = 429


class QueueFull(StrataError):
    code = "queue_full"
    http_status = 503


class Cancelled(StrataError):
    code = "cancelled"
    http_status = 409


class TimeoutExceeded(StrataError):
    code = "timeout"
    http_status = 504
