"""Vendored copy of chat_insights.contract.models.

Kept verbatim — parity is enforced by `tests/test_contract_parity.py`.
Do NOT modify without updating the server contract in lockstep.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ToolCall(BaseModel):
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    tool_call_id: str
    content: str
    is_error: bool = False
    error_type: str | None = None
    latency_ms: int | None = None


class Attachment(BaseModel):
    kind: Literal["image", "url", "file", "other"] = "other"
    ref: str
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ThinkingBlock(BaseModel):
    text: str
    signature: str | None = None


class TurnUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


class ToolSchema(BaseModel):
    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)


class Turn(BaseModel):
    role: Literal["user", "assistant", "system", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    attachments: list[Attachment] = Field(default_factory=list)
    timestamp: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    model: str | None = None
    usage: TurnUsage | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    time_to_first_token_ms: int | None = None
    stop_reason: str | None = None
    thinking: list[ThinkingBlock] = Field(default_factory=list)
    request_id: str | None = None

    system_prompt: str | None = None

    @classmethod
    def from_anthropic_message(
        cls,
        message: Any,
        *,
        latency_ms: int | None = None,
        time_to_first_token_ms: int | None = None,
    ) -> Turn:
        """Build an assistant Turn from an `anthropic.types.Message`.

        Accepts the raw SDK object — extracts content, tool_calls, thinking,
        usage, stop_reason, request_id, and model.
        """
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking: list[ThinkingBlock] = []

        for block in getattr(message, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                content_parts.append(getattr(block, "text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        input=dict(getattr(block, "input", {}) or {}),
                    )
                )
            elif btype == "thinking":
                thinking.append(
                    ThinkingBlock(
                        text=getattr(block, "thinking", ""),
                        signature=getattr(block, "signature", None),
                    )
                )

        usage_obj = getattr(message, "usage", None)
        usage = None
        if usage_obj is not None:
            usage = TurnUsage(
                input_tokens=getattr(usage_obj, "input_tokens", None),
                output_tokens=getattr(usage_obj, "output_tokens", None),
                cache_read_input_tokens=getattr(usage_obj, "cache_read_input_tokens", None),
                cache_creation_input_tokens=getattr(
                    usage_obj, "cache_creation_input_tokens", None
                ),
            )

        return cls(
            role="assistant",
            content="\n".join(content_parts) if content_parts else None,
            tool_calls=tool_calls,
            thinking=thinking,
            model=getattr(message, "model", None),
            usage=usage,
            stop_reason=getattr(message, "stop_reason", None),
            request_id=getattr(message, "id", None),
            latency_ms=latency_ms,
            time_to_first_token_ms=time_to_first_token_ms,
        )


class ConversationPayload(BaseModel):
    external_id: str = Field(..., min_length=1, max_length=256)
    turns: list[Turn]
    outcome: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime | None = None
    finalized_at: datetime | None = None

    system_prompt: str | None = None
    available_tools: list[ToolSchema] = Field(default_factory=list)
    agent_version: str | None = None
    agent_config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("turns")
    @classmethod
    def _turns_not_empty(cls, v: list[Turn]) -> list[Turn]:
        if not v:
            raise ValueError("turns must not be empty")
        return v


class ConversationIngestResponse(BaseModel):
    conversation_id: str
    external_id: str
    queued_analyzers: list[str]


class AnalyzerRunSummary(BaseModel):
    id: str
    analyzer: str
    analyzer_version: str
    model: str | None
    status: str
    result: dict[str, Any] | None
    error: str | None
    cost_usd: float | None
    input_tokens: int | None
    output_tokens: int | None
    duration_ms: int | None
    created_at: datetime
    finished_at: datetime | None


class ConversationInsights(BaseModel):
    conversation_id: str
    external_id: str
    project_slug: str
    received_at: datetime
    finalized_at: datetime | None
    outcome: dict[str, Any] | None
    metadata: dict[str, Any]
    system_prompt: str | None = None
    available_tools: list[ToolSchema] = Field(default_factory=list)
    agent_version: str | None = None
    agent_config: dict[str, Any] = Field(default_factory=dict)
    runs: list[AnalyzerRunSummary]


class ConversationSummary(BaseModel):
    conversation_id: str
    external_id: str
    received_at: datetime
    finalized_at: datetime | None
    outcome: dict[str, Any] | None
    metadata: dict[str, Any]
    agent_version: str | None
    sentiment: str | None = None
    sentiment_score: float | None = None
    intent_fulfilled: Literal["yes", "no", "partial", "unclear"] | None = None
    outcome_label: str | None = None
    summary: str | None = None


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummary]
    limit: int
    offset: int
