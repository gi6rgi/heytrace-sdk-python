"""chat-insights Python SDK.

Quick start:

    from chat_insights_sdk import Client, ConversationPayload, Turn

    with Client(api_key="ci_...", project_slug="heyspark") as c:
        resp = c.submit_conversation(ConversationPayload(
            external_id="conv-123",
            turns=[Turn(role="user", content="hi")],
        ))
        print(c.get_insights(resp.conversation_id))
"""
from ._models import (
    Attachment,
    ConversationIngestResponse,
    ConversationInsights,
    ConversationListResponse,
    ConversationPayload,
    ConversationSummary,
    ThinkingBlock,
    ToolCall,
    ToolResult,
    ToolSchema,
    Turn,
    TurnUsage,
)
from .backfill import BackfillResult, backfill_conversations
from .builder import (
    ConversationBuilder,
    conversation,
    unwrap_anthropic_client,
    wrap_anthropic_client,
)
from .client import Client
from .errors import (
    AuthError,
    BadRequestError,
    ChatInsightsError,
    NotFoundError,
    RateLimitError,
    ServerError,
)

__version__ = "0.1.0"

__all__ = [
    "Client",
    "ConversationPayload",
    "ConversationIngestResponse",
    "ConversationInsights",
    "ConversationListResponse",
    "ConversationSummary",
    "Turn",
    "TurnUsage",
    "ToolCall",
    "ToolResult",
    "ToolSchema",
    "Attachment",
    "ThinkingBlock",
    "ConversationBuilder",
    "conversation",
    "wrap_anthropic_client",
    "unwrap_anthropic_client",
    "backfill_conversations",
    "BackfillResult",
    "ChatInsightsError",
    "AuthError",
    "NotFoundError",
    "RateLimitError",
    "ServerError",
    "BadRequestError",
]
