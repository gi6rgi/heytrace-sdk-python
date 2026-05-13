"""Incremental conversation builder + Anthropic auto-capture helper.

Designed for the heySpark case: an agent loop wants to log every turn it
generates without manually constructing `ConversationPayload`. The builder
captures turns as they happen and flushes once when the conversation
finalizes.

Example:

    from chat_insights_sdk import Client, ConversationBuilder, Turn

    builder = ConversationBuilder(
        external_id=conv_id,
        agent_version=os.environ["GIT_SHA"],
        system_prompt=SYSTEM_PROMPT,
        available_tools=TOOL_SCHEMAS,
        metadata={"user_id": user_id, "plan": "free"},
    )
    builder.add_user("make me a 15s clip")

    # ... in the agent loop:
    msg = anthropic.messages.create(...)
    builder.add_anthropic_response(msg, latency_ms=842)

    builder.set_outcome({"status": "completed", "video_url": url})
    builder.submit(client)

Or use the context manager (auto-submits on clean exit; skips on exception):

    with conversation(client, external_id=conv_id, ...) as builder:
        builder.add_user("...")
        builder.add_anthropic_response(msg)
        builder.set_outcome({...})
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from ._models import (
    ConversationIngestResponse,
    ConversationPayload,
    ThinkingBlock,
    ToolCall,
    ToolResult,
    ToolSchema,
    Turn,
    TurnUsage,
)


class ConversationBuilder:
    """Mutable accumulator for a single conversation, finalized by `.submit()`."""

    def __init__(
        self,
        *,
        external_id: str,
        agent_version: str | None = None,
        system_prompt: str | None = None,
        available_tools: list[ToolSchema | dict[str, Any]] | None = None,
        agent_config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        started_at: datetime | None = None,
    ) -> None:
        self.external_id = external_id
        self.agent_version = agent_version
        self.system_prompt = system_prompt
        self.available_tools: list[ToolSchema] = [
            t if isinstance(t, ToolSchema) else ToolSchema.model_validate(t)
            for t in (available_tools or [])
        ]
        self.agent_config: dict[str, Any] = agent_config or {}
        self.metadata: dict[str, Any] = metadata or {}
        self.started_at = started_at or datetime.now(UTC)
        self.turns: list[Turn] = []
        self.outcome: dict[str, Any] | None = None
        self._finalized = False

    # ── adding turns ────────────────────────────────────────────────────────

    def add_user(
        self,
        content: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.turns.append(
            Turn(
                role="user",
                content=content,
                attachments=attachments or [],
                metadata=metadata or {},
                timestamp=datetime.now(UTC),
            )
        )

    def add_assistant_text(
        self,
        content: str,
        *,
        model: str | None = None,
        latency_ms: int | None = None,
    ) -> None:
        self.turns.append(
            Turn(
                role="assistant",
                content=content,
                model=model,
                latency_ms=latency_ms,
                timestamp=datetime.now(UTC),
            )
        )

    def add_tool_result(
        self,
        tool_call_id: str,
        content: str,
        *,
        is_error: bool = False,
        error_type: str | None = None,
        latency_ms: int | None = None,
    ) -> None:
        """Append a tool/user turn carrying a tool result back to the model."""
        self.turns.append(
            Turn(
                role="tool",
                tool_results=[
                    ToolResult(
                        tool_call_id=tool_call_id,
                        content=content,
                        is_error=is_error,
                        error_type=error_type,
                        latency_ms=latency_ms,
                    )
                ],
                timestamp=datetime.now(UTC),
            )
        )

    def add_turn(self, turn: Turn) -> None:
        """Append a fully-formed Turn (for advanced cases)."""
        self.turns.append(turn)

    def add_anthropic_response(
        self,
        message: Any,
        *,
        latency_ms: int | None = None,
        time_to_first_token_ms: int | None = None,
        system_prompt: str | None = None,
    ) -> Turn:
        """Append an assistant Turn built from `anthropic.types.Message`.

        Returns the appended Turn so the caller can inspect tool_calls and
        dispatch them — the typical agent-loop pattern.

        `system_prompt`, if provided, is stamped onto this specific turn —
        used by `wrap_anthropic_client` to record the system that was
        actually active for this call (phases / dynamic prompts).
        """
        turn = Turn.from_anthropic_message(
            message,
            latency_ms=latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
        )
        turn.timestamp = datetime.now(UTC)
        if system_prompt is not None:
            turn.system_prompt = system_prompt
        self.turns.append(turn)
        return turn

    # ── outcome / metadata ──────────────────────────────────────────────────

    def set_outcome(self, outcome: dict[str, Any]) -> None:
        self.outcome = outcome

    def merge_metadata(self, **fields: Any) -> None:
        self.metadata.update(fields)

    # ── finalize ────────────────────────────────────────────────────────────

    def build(self, *, finalized_at: datetime | None = None) -> ConversationPayload:
        if not self.turns:
            raise ValueError("cannot build conversation with no turns")
        # Conv-level system_prompt is a back-compat "summary" — first prompt
        # we observed during the agent loop, or whatever was passed explicitly
        # to the builder constructor. The full per-phase truth lives on each
        # Turn.system_prompt.
        conv_prompt = self.system_prompt
        if conv_prompt is None:
            for t in self.turns:
                if t.system_prompt:
                    conv_prompt = t.system_prompt
                    break
        return ConversationPayload(
            external_id=self.external_id,
            turns=self.turns,
            outcome=self.outcome,
            metadata=self.metadata,
            started_at=self.started_at,
            finalized_at=finalized_at or datetime.now(UTC),
            system_prompt=conv_prompt,
            available_tools=self.available_tools,
            agent_version=self.agent_version,
            agent_config=self.agent_config,
        )

    def submit(
        self, client: Any, *, finalized_at: datetime | None = None
    ) -> ConversationIngestResponse:
        """Build the payload and POST it via the provided Client."""
        if self._finalized:
            raise RuntimeError("builder already submitted")
        self._finalized = True
        payload = self.build(finalized_at=finalized_at)
        return client.submit_conversation(payload)


@contextmanager
def conversation(
    client: Any,
    *,
    external_id: str,
    agent_version: str | None = None,
    system_prompt: str | None = None,
    available_tools: list[ToolSchema | dict[str, Any]] | None = None,
    agent_config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    submit_on_exception: bool = False,
) -> Iterator[ConversationBuilder]:
    """Context manager that auto-submits on clean exit.

    On exception: by default the payload is dropped (caller can opt in to
    submit-anyway by passing `submit_on_exception=True` — useful when you want
    to capture failed/aborted conversations for analysis).
    """
    builder = ConversationBuilder(
        external_id=external_id,
        agent_version=agent_version,
        system_prompt=system_prompt,
        available_tools=available_tools,
        agent_config=agent_config,
        metadata=metadata,
    )
    error: BaseException | None = None
    try:
        yield builder
    except BaseException as e:  # noqa: BLE001
        error = e
        raise
    finally:
        if builder.turns and (error is None or submit_on_exception):
            try:
                builder.submit(client)
            except Exception:  # noqa: BLE001 — never let analytics break the caller
                pass


# ── Anthropic auto-capture ──────────────────────────────────────────────────


def _extract_system_prompt(value: Any) -> str | None:
    """Normalize Anthropic's `system` param into a single string.

    Anthropic accepts either:
      - a plain string
      - a list of content blocks: [{type: "text", text: "...", cache_control?}, ...]

    For caching-block layouts we concatenate the text parts in order.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def _extract_tool_schemas(value: Any) -> list[ToolSchema]:
    """Normalize Anthropic's `tools` param into ToolSchema objects."""
    if not isinstance(value, list):
        return []
    out: list[ToolSchema] = []
    for tool in value:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not isinstance(name, str):
            continue
        out.append(
            ToolSchema(
                name=name,
                description=tool.get("description"),
                input_schema=tool.get("input_schema", {}) or {},
            )
        )
    return out


def wrap_anthropic_client(client: Any, builder: ConversationBuilder) -> Any:
    """Monkey-patch `client.messages.create` to auto-append every response.

    Returns the same client object for chaining. The patch is *additive* — it
    captures the response into the builder AND returns it normally to the
    caller so existing agent logic doesn't change.

    Auto-captures three things from each call:
      - the assistant turn built from the response
      - the `system=` kwarg, stamped onto that turn (phase-aware) AND, on the
        first observed call, onto the builder's conv-level system_prompt
      - the `tools=` kwarg, captured into the builder if it hasn't been told

    Re-wrapping the same client over multiple conversations: pass a fresh
    builder each time; the previous wrap is replaced.
    """
    messages = client.messages

    # Restore any previous wrap so re-wrapping doesn't compose.
    original = getattr(messages, "_chat_insights_original_create", None)
    if original is None:
        original = messages.create
        messages._chat_insights_original_create = original

    def wrapped_create(*args: Any, **kwargs: Any) -> Any:
        system_prompt = _extract_system_prompt(kwargs.get("system"))
        if builder.system_prompt is None and system_prompt:
            builder.system_prompt = system_prompt
        if not builder.available_tools:
            tools = _extract_tool_schemas(kwargs.get("tools"))
            if tools:
                builder.available_tools = tools

        t0 = time.monotonic()
        msg = original(*args, **kwargs)
        latency_ms = int((time.monotonic() - t0) * 1000)
        try:
            builder.add_anthropic_response(
                msg, latency_ms=latency_ms, system_prompt=system_prompt
            )
        except Exception:  # noqa: BLE001 — never break the caller
            pass
        return msg

    messages.create = wrapped_create
    return client


def unwrap_anthropic_client(client: Any) -> Any:
    """Undo `wrap_anthropic_client`. Safe to call repeatedly."""
    messages = client.messages
    original = getattr(messages, "_chat_insights_original_create", None)
    if original is not None:
        messages.create = original
        del messages._chat_insights_original_create
    return client


__all__ = [
    "ConversationBuilder",
    "conversation",
    "wrap_anthropic_client",
    "unwrap_anthropic_client",
    "ToolCall",
    "ToolResult",
    "ThinkingBlock",
    "TurnUsage",
]
