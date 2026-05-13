# chat-insights-sdk

Python client for the chat-insights service.

## Install

```bash
pip install -e sdks/python                 # from the monorepo
# (PyPI publication: TBD)
```

## Quick start

```python
from chat_insights_sdk import Client, ConversationPayload, Turn

with Client(
    api_key="ci_...",
    project_slug="heyspark",
    base_url="https://chat-insights.internal",
) as c:
    resp = c.submit_conversation(ConversationPayload(
        external_id="conv-123",
        turns=[Turn(role="user", content="make me a 15s video")],
    ))

    insights = c.get_insights(resp.conversation_id)
    print(insights.runs[0].result)
```

The server is idempotent on `external_id`, so retrying `submit_conversation`
with the same payload is safe — re-submitting overwrites the conversation and
re-queues the analyzers.

## Submitting rich agent data

The contract captures everything you need to analyze an agent (not just the
transcript): system prompt, available tools, per-turn model / usage /
stop_reason / thinking, request_id, agent_version.

```python
from chat_insights_sdk import (
    ConversationPayload, Turn, TurnUsage, ToolSchema, ThinkingBlock,
)

payload = ConversationPayload(
    external_id="conv-456",
    agent_version="2026.05.10-rc1",
    system_prompt=open("prompts/agent.md").read(),
    available_tools=[
        ToolSchema(name="search", description="web search",
                   input_schema={"type": "object", "properties": {"q": {"type": "string"}}}),
    ],
    agent_config={"default_model": "claude-opus-4-7", "temperature": 0.2},
    turns=[
        Turn(role="user", content="..."),
        Turn(
            role="assistant",
            content="...",
            model="claude-opus-4-7",
            usage=TurnUsage(input_tokens=1200, output_tokens=80, cache_read_input_tokens=1000),
            cost_usd=0.018,
            latency_ms=842,
            stop_reason="end_turn",
            thinking=[ThinkingBlock(text="reasoning...")],
            request_id="msg_01abc",
        ),
    ],
)
```

### From a raw Anthropic Message

If you're already using the `anthropic` Python SDK, skip the manual mapping:

```python
import anthropic, time
from chat_insights_sdk import Turn

client = anthropic.Anthropic()
t0 = time.monotonic()
msg = client.messages.create(model="claude-opus-4-7", max_tokens=1024, messages=[...])
turn = Turn.from_anthropic_message(msg, latency_ms=int((time.monotonic() - t0) * 1000))
```

This extracts content, tool calls, thinking blocks, usage, stop_reason, and
request_id in one call.

## Live capture: ConversationBuilder

For instrumenting a running agent loop (one turn at a time) rather than
constructing a payload by hand:

```python
from chat_insights_sdk import (
    Client, ConversationBuilder, wrap_anthropic_client, unwrap_anthropic_client,
)

builder = ConversationBuilder(
    external_id=conversation_id,
    agent_version=os.environ["GIT_SHA"],
    system_prompt=SYSTEM_PROMPT,
    available_tools=TOOL_DEFINITIONS,
    metadata={"user_id": user_id},
)
builder.add_user(user_message)

# Auto-capture every messages.create() call:
wrap_anthropic_client(anthropic_client, builder)
try:
    # ... run the agent loop unchanged ...
    for block in response.content:
        if block.type == "tool_use":
            result = call_tool(block.name, block.input)
            builder.add_tool_result(block.id, str(result), is_error=False)
finally:
    unwrap_anthropic_client(anthropic_client)

builder.set_outcome({"status": "completed", "fulfilled": True})
builder.submit(client)
```

Or use the context manager (auto-submits on clean exit):

```python
from chat_insights_sdk import conversation

with conversation(client, external_id=conv_id, agent_version="v1") as b:
    b.add_user("hi")
    b.add_assistant_text("hello")
```

See `INTEGRATION_HEYSPARK.md` for a worked end-to-end example.

## Backfill

For bulk-loading historical conversations from your database:

```python
from chat_insights_sdk import Client, backfill_conversations, ConversationPayload

def stream_conversations():
    for row in db.execute("select id, transcript_json, ... from conversations"):
        yield ConversationPayload.model_validate({
            "external_id": row["id"],
            "turns": row["transcript_json"],
            # ...
        })

with Client(api_key="ci_...", project_slug="heyspark") as c:
    result = backfill_conversations(
        stream_conversations(),
        client=c,
        concurrency=8,
        on_error="collect",   # "raise" | "skip" | "collect"
    )
    print(f"ok={result.ok} failed={result.failed}")
    for ext_id, exc in result.errors:
        print(ext_id, "->", exc)
```

## Errors

| Status | Exception |
|--------|-----------|
| 401/403 | `AuthError` |
| 404 | `NotFoundError` |
| 400/422 | `BadRequestError` |
| 429, 5xx | retried (exp. backoff 0.5/1/2s, 3 attempts), then `RateLimitError` / `ServerError` |

All extend `ChatInsightsError`.

## Tests

```bash
cd sdks/python
pip install -e .[dev]
pytest
```

The parity test asserts that the vendored models in `_models.py` stay in lockstep
with `src/chat_insights/contract/models.py` in the parent repo.
