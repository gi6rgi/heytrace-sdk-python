"""Exception hierarchy."""
from __future__ import annotations


class ChatInsightsError(Exception):
    """Base for all SDK errors."""


class AuthError(ChatInsightsError):
    """401/403 — bad or missing API key."""


class NotFoundError(ChatInsightsError):
    """404."""


class RateLimitError(ChatInsightsError):
    """429. Retried automatically; surfaces only after retries exhausted."""


class ServerError(ChatInsightsError):
    """5xx. Retried automatically; surfaces only after retries exhausted."""


class BadRequestError(ChatInsightsError):
    """400 / 422 — payload rejected by the server."""
