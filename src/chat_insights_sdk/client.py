"""Sync HTTP client for the chat-insights service."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import httpx

from ._models import (
    ConversationIngestResponse,
    ConversationInsights,
    ConversationPayload,
)
from .errors import (
    AuthError,
    BadRequestError,
    ChatInsightsError,
    NotFoundError,
    RateLimitError,
    ServerError,
)

DEFAULT_TIMEOUT = 30.0
RETRY_BACKOFFS = (0.5, 1.0, 2.0)


class Client:
    """Sync client.

    Usage:
        with Client(api_key="ci_...", project_slug="heyspark") as c:
            resp = c.submit_conversation(payload)
            insights = c.get_insights(resp.conversation_id)
    """

    def __init__(
        self,
        *,
        api_key: str,
        project_slug: str,
        base_url: str = "http://localhost:8001",
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = len(RETRY_BACKOFFS),
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        if not project_slug:
            raise ValueError("project_slug is required")
        self._project_slug = project_slug
        self._max_retries = max_retries
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    # ── lifecycle ───────────────────────────────────────────────────────────

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ── public API ──────────────────────────────────────────────────────────

    def submit_conversation(
        self, payload: ConversationPayload | dict[str, Any]
    ) -> ConversationIngestResponse:
        """POST /v1/projects/{slug}/conversations. Idempotent on `external_id`."""
        if isinstance(payload, dict):
            payload = ConversationPayload.model_validate(payload)
        body = payload.model_dump(mode="json", exclude_none=True)
        data = self._request(
            "POST",
            f"/v1/projects/{self._project_slug}/conversations",
            json=body,
        )
        return ConversationIngestResponse.model_validate(data)

    def get_insights(self, conversation_id: str) -> ConversationInsights:
        data = self._request(
            "GET",
            f"/v1/projects/{self._project_slug}/conversations/{conversation_id}/insights",
        )
        return ConversationInsights.model_validate(data)

    def list_conversations(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        outcome_label: str | None = None,
        agent_version: str | None = None,
        sentiment_below: float | None = None,
        metadata_eq: dict[str, Any] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List recent conversations with filters. Returns raw dict for now —
        callers can `ConversationListResponse.model_validate(...)` if needed."""
        params: dict[str, str] = {"limit": str(limit), "offset": str(offset)}
        if since is not None:
            params["since"] = since.isoformat()
        if until is not None:
            params["until"] = until.isoformat()
        if outcome_label is not None:
            params["outcome_label"] = outcome_label
        if agent_version is not None:
            params["agent_version"] = agent_version
        if sentiment_below is not None:
            params["sentiment_below"] = str(sentiment_below)
        if metadata_eq is not None:
            import json as _j
            params["metadata_eq"] = _j.dumps(metadata_eq)
        return self._request(
            "GET",
            f"/v1/projects/{self._project_slug}/conversations",
            params=params,
        )

    def rerun_analyzer(
        self,
        conversation_id: str,
        *,
        analyzer: str = "conversation",
        model: str | None = None,
        max_tokens: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Force-rerun one per-conversation analyzer with optional overrides."""
        body: dict[str, Any] = {"analyzer": analyzer}
        if model is not None:
            body["model"] = model
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if params is not None:
            body["params"] = params
        return self._request(
            "POST",
            f"/v1/projects/{self._project_slug}/conversations/{conversation_id}/rerun",
            json=body,
        )

    def get_metrics(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {}
        if since is not None:
            params["since"] = since.isoformat()
        if until is not None:
            params["until"] = until.isoformat()
        return self._request(
            "GET",
            f"/v1/projects/{self._project_slug}/metrics",
            params=params or None,
        )

    def health(self) -> bool:
        """Returns True if the service is up. Never raises."""
        try:
            r = self._http.get("/health")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    # ── internals ───────────────────────────────────────────────────────────

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, str] | None = None,
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._http.request(method, path, json=json, params=params)
            except httpx.HTTPError as e:
                last_exc = e
                if attempt < self._max_retries:
                    time.sleep(RETRY_BACKOFFS[min(attempt, len(RETRY_BACKOFFS) - 1)])
                    continue
                raise ServerError(f"network error: {e}") from e

            if 200 <= response.status_code < 300:
                if not response.content:
                    return None
                return response.json()

            # Retry on 429/5xx.
            if response.status_code in (429, 502, 503, 504) and attempt < self._max_retries:
                time.sleep(RETRY_BACKOFFS[min(attempt, len(RETRY_BACKOFFS) - 1)])
                continue

            _raise_for_status(response)

        # Loop fell through — only reachable when retries were exhausted on 429/5xx.
        if last_exc is not None:
            raise ServerError(f"network error after retries: {last_exc}") from last_exc
        raise ServerError("retries exhausted")


def _raise_for_status(response: httpx.Response) -> None:
    status = response.status_code
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text
    msg = f"HTTP {status}: {detail}"
    if status in (401, 403):
        raise AuthError(msg)
    if status == 404:
        raise NotFoundError(msg)
    if status == 429:
        raise RateLimitError(msg)
    if status in (400, 422):
        raise BadRequestError(msg)
    if 500 <= status < 600:
        raise ServerError(msg)
    raise ChatInsightsError(msg)
