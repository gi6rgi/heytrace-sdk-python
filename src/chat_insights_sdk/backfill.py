"""Concurrent backfill helper for bulk-loading historical conversations."""
from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Literal

from ._models import ConversationIngestResponse, ConversationPayload
from .client import Client

logger = logging.getLogger("chat_insights_sdk.backfill")


@dataclass
class BackfillResult:
    submitted: list[ConversationIngestResponse] = field(default_factory=list)
    errors: list[tuple[str, Exception]] = field(default_factory=list)

    @property
    def ok(self) -> int:
        return len(self.submitted)

    @property
    def failed(self) -> int:
        return len(self.errors)


def backfill_conversations(
    payloads: Iterable[ConversationPayload | dict[str, Any]],
    *,
    client: Client,
    concurrency: int = 5,
    on_error: Literal["raise", "skip", "collect"] = "collect",
) -> BackfillResult:
    """Push many conversations concurrently. Server is idempotent on `external_id`.

    on_error:
        "raise"   — stop on the first failure and propagate.
        "skip"    — log and drop failures.
        "collect" — return them in `result.errors` (default).
    """
    result = BackfillResult()

    def _submit(p: ConversationPayload | dict[str, Any]) -> ConversationIngestResponse:
        return client.submit_conversation(p)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for p in payloads:
            ext_id = (
                p.external_id if isinstance(p, ConversationPayload) else p.get("external_id", "?")
            )
            futures[pool.submit(_submit, p)] = ext_id

        for fut in as_completed(futures):
            ext_id = futures[fut]
            try:
                result.submitted.append(fut.result())
            except Exception as e:
                if on_error == "raise":
                    raise
                if on_error == "skip":
                    logger.warning("backfill skipped %s: %s", ext_id, e)
                else:
                    result.errors.append((ext_id, e))

    return result
