"""Client tests via httpx.MockTransport — no live server needed."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest
from chat_insights_sdk import (
    Client,
    ConversationPayload,
    ThinkingBlock,
    ToolSchema,
    Turn,
    TurnUsage,
)
from chat_insights_sdk.backfill import backfill_conversations
from chat_insights_sdk.errors import AuthError, BadRequestError, NotFoundError, ServerError


def _mock_client(handler) -> Client:
    return Client(
        api_key="ci_test",
        project_slug="heyspark",
        base_url="http://test",
        transport=httpx.MockTransport(handler),
    )


def test_submit_conversation_sends_payload_and_auth():
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["auth"] = req.headers.get("authorization")
        captured["path"] = req.url.path
        captured["body"] = json.loads(req.content)
        return httpx.Response(
            202,
            json={
                "conversation_id": "00000000-0000-0000-0000-000000000001",
                "external_id": "conv-1",
                "queued_analyzers": ["conversation"],
            },
        )

    with _mock_client(handler) as c:
        resp = c.submit_conversation(
            ConversationPayload(
                external_id="conv-1",
                system_prompt="be helpful",
                available_tools=[ToolSchema(name="search")],
                agent_version="v1.2.3",
                turns=[
                    Turn(role="user", content="hi"),
                    Turn(
                        role="assistant",
                        content="hello",
                        model="claude-opus-4-7",
                        usage=TurnUsage(input_tokens=10, output_tokens=2),
                        stop_reason="end_turn",
                        thinking=[ThinkingBlock(text="greet back")],
                    ),
                ],
            )
        )

    assert captured["auth"] == "Bearer ci_test"
    assert captured["path"] == "/v1/projects/heyspark/conversations"
    assert captured["body"]["system_prompt"] == "be helpful"
    assert captured["body"]["agent_version"] == "v1.2.3"
    assert captured["body"]["available_tools"][0]["name"] == "search"
    assert captured["body"]["turns"][1]["model"] == "claude-opus-4-7"
    assert captured["body"]["turns"][1]["usage"]["input_tokens"] == 10
    assert captured["body"]["turns"][1]["thinking"][0]["text"] == "greet back"
    assert resp.queued_analyzers == ["conversation"]


def test_submit_accepts_raw_dict():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            202,
            json={"conversation_id": "x", "external_id": "y", "queued_analyzers": []},
        )

    with _mock_client(handler) as c:
        resp = c.submit_conversation(
            {"external_id": "y", "turns": [{"role": "user", "content": "hi"}]}
        )
    assert resp.external_id == "y"


def test_submit_rejects_bad_dict_with_pydantic_error():
    with _mock_client(lambda r: httpx.Response(202)) as c:
        with pytest.raises(Exception):
            c.submit_conversation({"external_id": "x", "turns": []})  # empty turns


def test_auth_error_maps():
    def handler(req):
        return httpx.Response(401, json={"detail": "bad key"})

    with _mock_client(handler) as c:
        with pytest.raises(AuthError, match="bad key"):
            c.submit_conversation(
                ConversationPayload(external_id="x", turns=[Turn(role="user", content="hi")])
            )


def test_not_found_maps():
    def handler(req):
        return httpx.Response(404, json={"detail": "nope"})

    with _mock_client(handler) as c:
        with pytest.raises(NotFoundError):
            c.get_insights("00000000-0000-0000-0000-000000000000")


def test_bad_request_maps():
    def handler(req):
        return httpx.Response(422, json={"detail": "bad payload"})

    with _mock_client(handler) as c:
        with pytest.raises(BadRequestError):
            c.submit_conversation(
                ConversationPayload(external_id="x", turns=[Turn(role="user", content="hi")])
            )


def test_5xx_retries_then_succeeds():
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        if state["n"] < 3:
            return httpx.Response(503, json={"detail": "transient"})
        return httpx.Response(
            202,
            json={"conversation_id": "ok", "external_id": "z", "queued_analyzers": []},
        )

    # Force the retries to be near-instant to keep the test fast.
    c = Client(
        api_key="ci_test",
        project_slug="heyspark",
        base_url="http://test",
        transport=httpx.MockTransport(handler),
    )
    import chat_insights_sdk.client as client_mod
    client_mod.RETRY_BACKOFFS = (0.0, 0.0, 0.0)
    resp = c.submit_conversation(
        ConversationPayload(external_id="z", turns=[Turn(role="user", content="hi")])
    )
    assert resp.conversation_id == "ok"
    assert state["n"] == 3
    c.close()


def test_5xx_eventually_raises_server_error():
    def handler(req):
        return httpx.Response(503, json={"detail": "down"})

    import chat_insights_sdk.client as client_mod
    client_mod.RETRY_BACKOFFS = (0.0, 0.0, 0.0)
    c = _mock_client(handler)
    with pytest.raises(ServerError):
        c.submit_conversation(
            ConversationPayload(external_id="x", turns=[Turn(role="user", content="hi")])
        )
    c.close()


def test_get_metrics_passes_query_params():
    captured: dict = {}

    def handler(req):
        captured["query"] = dict(req.url.params)
        return httpx.Response(200, json={"analyzed_conversations": 0})

    since = datetime(2026, 1, 1, tzinfo=UTC)
    with _mock_client(handler) as c:
        c.get_metrics(since=since)
    assert captured["query"]["since"].startswith("2026-01-01")


def test_health_returns_bool():
    with _mock_client(lambda r: httpx.Response(200, json={"status": "ok"})) as c:
        assert c.health() is True
    with _mock_client(lambda r: httpx.Response(500)) as c:
        assert c.health() is False


def test_backfill_collects_errors_by_default():
    import chat_insights_sdk.client as client_mod
    client_mod.RETRY_BACKOFFS = (0.0, 0.0, 0.0)

    def handler(req):
        body = json.loads(req.content)
        if body["external_id"] == "bad":
            return httpx.Response(422, json={"detail": "nope"})
        return httpx.Response(
            202,
            json={
                "conversation_id": body["external_id"] + "-uuid",
                "external_id": body["external_id"],
                "queued_analyzers": [],
            },
        )

    c = _mock_client(handler)
    payloads = [
        ConversationPayload(external_id=eid, turns=[Turn(role="user", content="hi")])
        for eid in ("good-1", "bad", "good-2")
    ]
    result = backfill_conversations(payloads, client=c, concurrency=3)
    c.close()

    assert result.ok == 2
    assert result.failed == 1
    assert result.errors[0][0] == "bad"


def test_turn_from_anthropic_message():
    """Smoke-test the helper with a duck-typed Anthropic Message."""

    class _U:
        input_tokens = 100
        output_tokens = 20
        cache_read_input_tokens = 50
        cache_creation_input_tokens = None

    class _TextBlock:
        type = "text"
        text = "Hello there"

    class _ToolBlock:
        type = "tool_use"
        id = "tu_1"
        name = "search"
        input = {"q": "x"}

    class _ThinkingBlk:
        type = "thinking"
        thinking = "I should greet the user"
        signature = "sig_abc"

    class _Msg:
        id = "msg_xyz"
        model = "claude-opus-4-7"
        stop_reason = "end_turn"
        usage = _U()
        content = [_TextBlock(), _ToolBlock(), _ThinkingBlk()]

    t = Turn.from_anthropic_message(_Msg(), latency_ms=842)
    assert t.role == "assistant"
    assert t.content == "Hello there"
    assert t.tool_calls[0].name == "search"
    assert t.thinking[0].text.startswith("I should greet")
    assert t.thinking[0].signature == "sig_abc"
    assert t.model == "claude-opus-4-7"
    assert t.stop_reason == "end_turn"
    assert t.request_id == "msg_xyz"
    assert t.usage.cache_read_input_tokens == 50
    assert t.latency_ms == 842
