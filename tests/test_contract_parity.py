"""Assert the SDK's vendored models match the server contract field-for-field.

If this test fails: someone changed `src/chat_insights/contract/models.py` without
mirroring the change in `sdks/python/src/chat_insights_sdk/_models.py` (or vice
versa). Update both in lockstep.
"""
from __future__ import annotations

import pytest

# Skip cleanly when the SDK is installed standalone (no server source on path).
chat_insights = pytest.importorskip("chat_insights.contract.models")

from chat_insights_sdk import _models as sdk_models  # noqa: E402

CLASSES = [
    "ToolCall",
    "ToolResult",
    "Attachment",
    "ThinkingBlock",
    "TurnUsage",
    "ToolSchema",
    "Turn",
    "ConversationPayload",
    "ConversationIngestResponse",
    "AnalyzerRunSummary",
    "ConversationInsights",
]


@pytest.mark.parametrize("cls_name", CLASSES)
def test_field_set_parity(cls_name: str) -> None:
    server_cls = getattr(chat_insights, cls_name)
    sdk_cls = getattr(sdk_models, cls_name)
    assert set(server_cls.model_fields.keys()) == set(sdk_cls.model_fields.keys()), (
        f"{cls_name}: SDK and server contract have diverged. "
        f"Server fields: {sorted(server_cls.model_fields)} | "
        f"SDK fields: {sorted(sdk_cls.model_fields)}"
    )
