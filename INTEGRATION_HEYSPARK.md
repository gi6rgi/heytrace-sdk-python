# heySpark integration guide

End-to-end recipe for wiring `heyspark_v3_backend` into `chat-insights`. Two
phases:

1. **Live capture** — instrument the agent loop in `app/services/chat.py` so
   every new conversation gets submitted with rich per-turn data (model,
   usage, stop_reason, thinking, tool calls/results).
2. **Backfill** — push existing `conversations` + `messages` from the heySpark
   DB. Limited by what heySpark currently persists (text only), so historical
   data won't have tool-call-level analysis, but you still get sentiment /
   intent_fulfilled / topics.

Read both phases before starting — they share env vars and a bootstrap step.

---

## 0. Bootstrap (run once)

In `chat-insights`, with the service running:

```bash
# Create org + project. Save the api_key — it's only shown once.
curl -s -X POST http://localhost:8001/v1/admin/organizations \
  -H "Authorization: Bearer $CI_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"name":"heyspark"}'
# → {"org_id":"...","name":"heyspark"}

curl -s -X POST http://localhost:8001/v1/admin/projects \
  -H "Authorization: Bearer $CI_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"org_id":"<from above>","slug":"heyspark","name":"heyspark prod"}'
# → {"project_id":"...","slug":"heyspark","api_key":"ci_..."}
```

Add to heySpark `.env`:

```bash
CI_BASE_URL=http://chat-insights.internal:8001   # or wherever it runs
CI_API_KEY=ci_...                                # from bootstrap above
CI_PROJECT_SLUG=heyspark
HEYSPARK_AGENT_VERSION=2026.05.10-rc1            # bump per deploy; git SHA also fine
```

Install the SDK in heySpark:

```bash
# from heyspark_v3_backend/
uv add chat-insights-sdk@file:///<absolute>/chat-insights/sdks/python
# (or publish to PyPI / private index later)
```

---

## Phase 1 — live capture in `app/services/chat.py`

### 1.1 Settings (`app/core/config.py`)

Add three fields (lines ~22 area, alongside `anthropic_model`):

```python
class Settings(BaseSettings):
    # … existing fields …
    ci_base_url: str | None = None
    ci_api_key: str | None = None
    ci_project_slug: str = "heyspark"
    agent_version: str = "dev"   # populated by deploy: env HEYSPARK_AGENT_VERSION
```

This way `chat-insights` integration is opt-in: if `ci_api_key` is unset, no
calls are made. Add the deploy step that populates `HEYSPARK_AGENT_VERSION` to
git SHA in your CI.

### 1.2 A module-level client (`app/services/analytics.py`, new file)

```python
"""Thin wrapper around chat_insights_sdk.Client — keeps it singleton-ish."""
from __future__ import annotations

import functools
import logging
from typing import Any

from chat_insights_sdk import (
    Client,
    ConversationBuilder,
    wrap_anthropic_client,
)

from app.core.config import settings

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def get_client() -> Client | None:
    """Return a cached Client or None when integration is disabled."""
    if not settings.ci_api_key or not settings.ci_base_url:
        logger.info("chat-insights disabled (CI_API_KEY/CI_BASE_URL unset)")
        return None
    return Client(
        api_key=settings.ci_api_key,
        project_slug=settings.ci_project_slug,
        base_url=settings.ci_base_url,
    )


def make_builder(conversation_id: str, *, user_id: str, **extra: Any) -> ConversationBuilder:
    """Build a ConversationBuilder pre-populated with heySpark context."""
    return ConversationBuilder(
        external_id=conversation_id,
        agent_version=settings.agent_version,
        agent_config={"default_model": settings.anthropic_model},
        metadata={"user_id": user_id, **extra},
    )
```

`system_prompt` and `available_tools` are **omitted on purpose**: `wrap_anthropic_client`
captures them automatically from each `messages.create()` call. For phase-based agents
(heySpark's phase1 → phase2 pattern), every call's `system=...` kwarg is stamped onto
the corresponding assistant turn — the analyzer sees the actual prompt that was active
when each turn was generated, not just the one passed at conversation start.

If you DO want to pin a specific prompt as the "canonical" one at conversation level
(e.g., for the legacy `conversations.system_prompt` UI summary), pass
`system_prompt=...` explicitly — that wins over the auto-captured value.

### 1.3 Instrument the agent loop

Find the loop in `app/services/chat.py` (around lines 222–707, especially the
`response = client.messages.create(...)` and the tool-dispatch loop). Wrap it:

```diff
+ from app.services.analytics import get_client, make_builder
+ from chat_insights_sdk import wrap_anthropic_client, unwrap_anthropic_client

  async def run_agent_turn(
      conversation_id: str,
      user_id: str,
      user_message: str,
      ...
  ):
      anthropic_client = get_anthropic_client()
+     ci_client = get_client()
+     builder = make_builder(conversation_id, user_id=user_id) if ci_client else None
+     if builder:
+         wrap_anthropic_client(anthropic_client, builder)
+         builder.add_user(user_message)
+     try:
          # ── existing agent loop unchanged ─────────────────────────────────
          while not finished:
              response = anthropic_client.messages.create(...)
              # builder.add_anthropic_response(response) happens AUTOMATICALLY
              # via the wrap — you don't need to call it explicitly.

              for block in response.content:
                  if block.type == "tool_use":
                      tool_result = await dispatch_tool(block.name, block.input)
+                     if builder:
+                         builder.add_tool_result(
+                             tool_call_id=block.id,
+                             content=str(tool_result.content),
+                             is_error=tool_result.is_error,
+                         )
                      # … existing handling …
          # ─────────────────────────────────────────────────────────────────
+     finally:
+         if builder:
+             unwrap_anthropic_client(anthropic_client)
```

### 1.4 Submit on completion

When the conversation finalizes (heySpark sets `conversations.status='completed'`),
call:

```python
if builder:
    builder.set_outcome({
        "status": conversation.status,                       # 'completed'
        "fulfilled": project.status == ProjectStatus.completed,
        "video_url": project.video_url,
        "project_status": project.status,
    })
    builder.merge_metadata(
        collection_id=str(conversation.collection_id) if conversation.collection_id else None,
        aspect_ratio=conversation.initial_aspect_ratio,
    )
    try:
        builder.submit(ci_client)
    except Exception as e:
        logger.warning("chat-insights submit failed: %s", e)   # never raise
```

**Idempotency:** safe to call `submit` multiple times for the same
`external_id` — the server upserts. If you don't know when the conversation
"finalizes," call it both on `status=completed` and on error paths.

---

## Phase 2 — backfill historical conversations

Limited fidelity: heySpark's `messages` table stores only role + plain text.
You won't get per-turn model, usage, stop_reason, or tool calls in the
analyzer's view — only text + sentiment + topics + a coarse `outcome_label`.

Place this in `heyspark_v3_backend/scripts/backfill_chat_insights.py`:

```python
"""One-shot backfill: push historical conversations to chat-insights.

Usage:
    uv run python scripts/backfill_chat_insights.py [--since 2026-01-01] [--limit 5000]

Safe to re-run: server is idempotent on external_id.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime

from sqlalchemy import select

from app.core.config import settings
from app.db.session import async_session_maker
from app.models.conversation import Conversation, Message
from app.models.project import Project, ProjectStatus

from chat_insights_sdk import (
    Client,
    ConversationPayload,
    Turn,
    backfill_conversations,
)


async def stream_payloads(since: datetime | None, limit: int):
    async with async_session_maker() as s:
        q = select(Conversation).where(
            Conversation.is_deleted.is_(False),
            Conversation.status == "completed",
        )
        if since:
            q = q.where(Conversation.created_at >= since)
        q = q.order_by(Conversation.created_at.desc()).limit(limit)
        convs = (await s.execute(q)).scalars().all()

        for conv in convs:
            msgs = (
                await s.execute(
                    select(Message)
                    .where(Message.conversation_id == conv.id)
                    .order_by(Message.created_at)
                )
            ).scalars().all()

            if not msgs:
                continue

            project = None
            if conv.collection_id:
                project = (
                    await s.execute(
                        select(Project).where(Project.conversation_id == conv.id).limit(1)
                    )
                ).scalar_one_or_none()

            yield ConversationPayload(
                external_id=str(conv.id),
                started_at=conv.created_at,
                finalized_at=conv.updated_at,
                agent_version="legacy-backfill",
                metadata={
                    "user_id": str(conv.user_id),
                    "aspect_ratio": conv.initial_aspect_ratio,
                    "collection_id": str(conv.collection_id) if conv.collection_id else None,
                },
                outcome={
                    "status": conv.status,
                    "fulfilled": project is not None
                    and project.status == ProjectStatus.completed,
                    "video_url": project.video_url if project else None,
                },
                turns=[
                    Turn(role=m.role, content=m.content, timestamp=m.created_at)
                    for m in msgs
                ],
            )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=lambda s: datetime.fromisoformat(s))
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    client = Client(
        api_key=settings.ci_api_key,
        project_slug=settings.ci_project_slug,
        base_url=settings.ci_base_url,
    )
    payloads = [p async for p in stream_payloads(args.since, args.limit)]
    print(f"backfilling {len(payloads)} conversations …")

    # backfill_conversations is sync; the SDK uses a ThreadPoolExecutor.
    # We've already materialized payloads above — pass them through.
    result = backfill_conversations(
        payloads, client=client, concurrency=args.concurrency, on_error="collect"
    )
    print(f"ok={result.ok} failed={result.failed}")
    for ext_id, exc in result.errors[:20]:
        print(f"  {ext_id} -> {exc}")
    client.close()


if __name__ == "__main__":
    asyncio.run(main())
```

Run it:

```bash
cd heyspark_v3_backend
uv run python scripts/backfill_chat_insights.py --since 2026-01-01
```

---

## What to look at after running

Three queries to validate end-to-end:

```bash
# Most recent stuck/abandoned conversations
curl -s "$CI_BASE_URL/v1/projects/heyspark/conversations?outcome_label=stuck&limit=20" \
  -H "Authorization: Bearer $CI_API_KEY" | jq '.conversations[] | {external_id, summary, sentiment_score}'

# Aggregate metrics for the last week
curl -s "$CI_BASE_URL/v1/projects/heyspark/metrics?since=$(date -v-7d +%Y-%m-%dT00:00:00)" \
  -H "Authorization: Bearer $CI_API_KEY" | jq

# Full insight for one conversation
chat-insights insights --conv <UUID>
```

When you change the agent prompt and want to compare:

```bash
# Re-run the analyzer on a single conversation with a different model
chat-insights rerun --conv <UUID> --model claude-haiku-4-5

# Or kick a PromptCritic batch over the worst conversations of the last 2 weeks
chat-insights critic start \
  --target-prompt phase2 \
  --since 2026-04-26 \
  --sample-size 50
```

---

## How prompts work (two independent stores — important!)

`chat-insights` keeps prompts in two distinct places. They are **not** linked
automatically. Confusing them is the most common integration mistake.

| Where it lives | What it is | Set by |
|---|---|---|
| `conversations.system_prompt` | Snapshot of the prompt that was actually used **for this conversation**. Free text, no name. | Auto: every payload's `system_prompt` field (filled by `ConversationBuilder`). |
| `projects.settings.prompts.<name>` | Named "target prompt" the `PromptCritic` batch analyzer will critique. One version stored. | Manual: `PUT /v1/admin/projects/heyspark/prompts/<name>`. |

The first one is for analysis (`ConversationAnalyzer` reads it to understand
what the agent was told). The second one is the canonical version that
`PromptCritic` proposes diffs against.

**heySpark needs to do both:**

1. Phase 1 capture already sends `system_prompt` on every conversation — no
   action needed beyond what's in section 1.2.
2. After each deploy that changes the system prompt, POST the new content to
   the named registry (e.g. from a CD step):

   ```bash
   curl -X PUT "$CI_BASE_URL/v1/admin/projects/heyspark/prompts/phase2" \
     -H "Authorization: Bearer $CI_ADMIN_TOKEN" \
     -H 'Content-Type: application/json' \
     -d "$(jq -n --arg c "$(cat app/prompts/phase2.md)" \
              --arg v "$HEYSPARK_AGENT_VERSION" \
              '{content:$c, version:$v}')"
   ```

   Register one `name` per logically distinct prompt — heySpark probably wants
   at least `phase1` (collection picking) and `phase2` (project creation), so
   `PromptCritic` can critique each independently.

3. Run `PromptCritic` against a specific name:

   ```bash
   chat-insights critic start --target-prompt phase2 --sample-size 50
   ```

### Caveats to remember

- **Drift risk**: the registry stores ONE version. If you deploy a new prompt
  but skip the PUT step, `PromptCritic` will be diffing against stale text and
  its suggestions will be wrong. Treat the PUT as part of the deploy.
- **No version history**: each PUT overwrites. If you want history, keep it
  in git — `chat-insights` is not a prompt CMS.
- **Snapshot ≠ registry**: a conversation's `system_prompt` is independent of
  what's in `projects.settings.prompts.<name>`. They can diverge without any
  error, by design.
- **ConversationAnalyzer is registry-free**: sentiment, intent_fulfilled,
  frustration signals all work from the snapshot alone. You only need the
  registry to run `PromptCritic`.

## Known limits / next steps

- **Token costs on the heySpark side**: SDK ingests `usage` per turn, but
  `cost_usd` per turn is left to the customer — heySpark doesn't compute it
  today. If you want it, multiply `usage.input_tokens`/`output_tokens` by
  Anthropic's price table before adding the turn. Alternatively wait for the
  ConversationAnalyzer's per-run cost.
- **PII**: heySpark stores `messages.content` as plain text. We don't redact
  on ingest in this MVP — make sure the chat-insights DB lives in the same
  trust boundary, or add a redactor before `builder.add_user(...)`.
- **Tool-call backfill**: not possible from historical heySpark data. Forward
  data via Phase 1 will have full fidelity.
