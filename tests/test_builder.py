"""Tests for ConversationBuilder + wrap_anthropic_client."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from chat_insights_sdk import (
    Client,
    ConversationBuilder,
    ToolSchema,
    conversation,
    unwrap_anthropic_client,
    wrap_anthropic_client,
)


def _mock_client(handler) -> Client:
    return Client(
        api_key="ci_test",
        project_slug="heyspark",
        base_url="http://test",
        transport=httpx.MockTransport(handler),
    )


def _fake_anthropic_msg(text: str = "ok", tool_uses: list[tuple[str, str, dict]] | None = None):
    blocks: list = []
    if text:
        blocks.append(SimpleNamespace(type="text", text=text))
    for tid, tname, tinput in tool_uses or []:
        blocks.append(SimpleNamespace(type="tool_use", id=tid, name=tname, input=tinput))
    return SimpleNamespace(
        id="msg_abc",
        model="claude-opus-4-7",
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
        ),
        content=blocks,
    )


def test_builder_accumulates_and_submits():
    captured: dict = {}

    def handler(req):
        captured["body"] = json.loads(req.content)
        return httpx.Response(
            202,
            json={
                "conversation_id": "conv-uuid",
                "external_id": "conv-1",
                "queued_analyzers": ["conversation"],
            },
        )

    builder = ConversationBuilder(
        external_id="conv-1",
        agent_version="v1.2.3",
        system_prompt="be helpful",
        available_tools=[ToolSchema(name="search")],
        metadata={"plan": "free"},
    )
    builder.add_user("make me a clip")
    builder.add_anthropic_response(_fake_anthropic_msg("here you go"), latency_ms=300)
    builder.set_outcome({"status": "completed"})

    with _mock_client(handler) as c:
        resp = builder.submit(c)

    body = captured["body"]
    assert body["external_id"] == "conv-1"
    assert body["agent_version"] == "v1.2.3"
    assert body["system_prompt"] == "be helpful"
    assert body["available_tools"][0]["name"] == "search"
    assert body["turns"][0]["role"] == "user"
    assert body["turns"][1]["role"] == "assistant"
    assert body["turns"][1]["model"] == "claude-opus-4-7"
    assert body["turns"][1]["usage"]["input_tokens"] == 100
    assert body["turns"][1]["latency_ms"] == 300
    assert body["outcome"] == {"status": "completed"}
    assert resp.conversation_id == "conv-uuid"


def test_builder_rejects_empty_submission():
    builder = ConversationBuilder(external_id="conv-empty")
    with _mock_client(lambda r: httpx.Response(202)) as c:
        with pytest.raises(ValueError, match="no turns"):
            builder.submit(c)


def test_builder_double_submit_raises():
    def handler(req):
        return httpx.Response(
            202, json={"conversation_id": "x", "external_id": "y", "queued_analyzers": []}
        )

    builder = ConversationBuilder(external_id="conv-x")
    builder.add_user("hi")
    with _mock_client(handler) as c:
        builder.submit(c)
        with pytest.raises(RuntimeError, match="already submitted"):
            builder.submit(c)


def test_context_manager_auto_submits():
    captured: dict = {}

    def handler(req):
        captured["body"] = json.loads(req.content)
        return httpx.Response(
            202, json={"conversation_id": "x", "external_id": "y", "queued_analyzers": []}
        )

    with _mock_client(handler) as c:
        with conversation(c, external_id="conv-ctx") as b:
            b.add_user("hi")
            b.add_assistant_text("hello")
    assert captured["body"]["external_id"] == "conv-ctx"
    assert len(captured["body"]["turns"]) == 2


def test_context_manager_drops_on_exception_by_default():
    state = {"submitted": 0}

    def handler(req):
        state["submitted"] += 1
        return httpx.Response(
            202, json={"conversation_id": "x", "external_id": "y", "queued_analyzers": []}
        )

    with _mock_client(handler) as c:
        with pytest.raises(RuntimeError):
            with conversation(c, external_id="conv-fail") as b:
                b.add_user("hi")
                raise RuntimeError("boom")
    assert state["submitted"] == 0


def test_context_manager_can_submit_on_exception():
    state = {"submitted": 0}

    def handler(req):
        state["submitted"] += 1
        return httpx.Response(
            202, json={"conversation_id": "x", "external_id": "y", "queued_analyzers": []}
        )

    with _mock_client(handler) as c:
        with pytest.raises(RuntimeError):
            with conversation(c, external_id="conv-fail", submit_on_exception=True) as b:
                b.add_user("hi")
                raise RuntimeError("boom")
    assert state["submitted"] == 1


def test_wrap_anthropic_client_captures_response():
    builder = ConversationBuilder(external_id="conv-wrap")
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kw: _fake_anthropic_msg("yo"))
    )
    wrap_anthropic_client(fake_client, builder)

    msg = fake_client.messages.create(model="claude-opus-4-7", messages=[])
    assert msg.content[0].text == "yo"

    # builder captured the response
    assert len(builder.turns) == 1
    assert builder.turns[0].role == "assistant"
    assert builder.turns[0].model == "claude-opus-4-7"
    assert builder.turns[0].latency_ms is not None
    assert builder.turns[0].latency_ms >= 0


def test_wrap_anthropic_is_re_wrappable_with_fresh_builder():
    builder1 = ConversationBuilder(external_id="c1")
    builder2 = ConversationBuilder(external_id="c2")
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kw: _fake_anthropic_msg("a"))
    )
    wrap_anthropic_client(fake_client, builder1)
    fake_client.messages.create()
    assert len(builder1.turns) == 1

    wrap_anthropic_client(fake_client, builder2)
    fake_client.messages.create()
    # Re-wrap replaces the active builder — builder1 doesn't keep accumulating.
    assert len(builder1.turns) == 1
    assert len(builder2.turns) == 1


def test_unwrap_restores_original():
    def original_create(**kw):
        return _fake_anthropic_msg("orig")
    fake_client = SimpleNamespace(messages=SimpleNamespace(create=original_create))
    builder = ConversationBuilder(external_id="c")
    wrap_anthropic_client(fake_client, builder)
    assert fake_client.messages.create is not original_create

    unwrap_anthropic_client(fake_client)
    assert fake_client.messages.create is original_create

    fake_client.messages.create()
    assert len(builder.turns) == 0


def test_wrap_capture_never_breaks_caller():
    """If the builder raises, the Anthropic call must still return normally."""
    builder = ConversationBuilder(external_id="c")
    # Force add_anthropic_response to raise:
    def boom(*a, **kw):
        raise RuntimeError("builder is broken")
    builder.add_anthropic_response = boom  # type: ignore[assignment]

    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kw: _fake_anthropic_msg("safe"))
    )
    wrap_anthropic_client(fake_client, builder)
    msg = fake_client.messages.create()
    assert msg.content[0].text == "safe"
