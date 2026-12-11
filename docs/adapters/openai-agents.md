# OpenAI Agents SDK integration (`OpenAIAdapter`)

Gives an OpenAI Agents SDK agent the customer's context across conversations. Build the
`Agent` with the adapter's dynamic instructions and tools. Run it with
`adapter.run_hooks(sid, user_input=text, auth=auth)` and call `await hooks.flush()` in a `finally`. Each
turn is ingested in one POST.

| | |
|---|---|
| Install | `pip install agent-context-sdk "openai-agents>=0.3"` |
| Import | `from agentic_context import OpenAIAdapter` |
| You need | A Beacon-registered `agent_id` and a per-user auth ([AUTH.md](../AUTH.md)) |
| Context modes | `"auto"` (default), `"manual"` |
| Ingest cadence | One POST per run, at `flush()` |

## How it fits together

```mermaid
flowchart LR
    IP[instructions_provider<br/>base + context + pack catalog] --> A[Agent]
    DT[default_tools<br/>recall_customer_context<br/>get_context_pack] --> A
    A --> RR["Runner.run(agent, text, hooks=hooks)"]
    RR --> F["hooks.flush() → one POST"]
```

## Steps

### 1. Create the adapter (once, at startup)

```python
from agentic_context import OpenAIAdapter

adapter = OpenAIAdapter(agent_id="support-bot")    # no credentials
```

### 2. Get the user's auth

Build one auth per user and reuse it. See [AUTH.md](../AUTH.md).

### 3. Wire it into the agent (per conversation)

```python
from agents import Agent

agent = Agent(
    name="support",
    instructions=adapter.instructions_provider(
        base="You are a helpful support agent.", session_id=sid, auth=auth,
    ),
    tools=[*adapter.default_tools(sid, valid_pack_ids=PACK_IDS, auth=auth), *my_tools],
)
```

### 4. Run a turn

```python
from agents import Runner

hooks = adapter.run_hooks(sid, user_input=user_text, auth=auth)   # new hooks every run
try:
    result = await Runner.run(agent, user_text, hooks=hooks)
finally:
    await hooks.flush()
reply = result.final_output
```

With `Runner.run_streamed(agent, user_text, hooks=hooks)`, put the `async for event in
result.stream_events()` loop inside the `try`.

### 5. Clean up

```python
await adapter.end_session(sid)
await adapter.release(auth)
await adapter.close()
```

## Integration example: request handler with a business tool

Set `SF_PRIVATE_KEY_FILE`, `SF_CONSUMER_KEY`, `SF_INTEGRATION_USER` and
`SF_LOGIN_HOST` first ([what they are](../AUTH.md#build-one-per-customer)).
`AGENT_ID` must be the agent id registered for your org.

```python
import asyncio
import os
from pathlib import Path

from agents import Agent, Runner, SQLiteSession, function_tool
from agentic_context import ContextAuth, OpenAIAdapter

AGENT_ID = "support-bot"
PACK_IDS: list[str] = []          # your published pack ids, or []; the SAME list on every call
PRIVATE_KEY = Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text()   # load from your secret store

adapter = OpenAIAdapter(agent_id=AGENT_ID)
_auths: dict[str, ContextAuth] = {}
_histories: dict[str, SQLiteSession] = {}   # the framework's own chat history, per conversation


@function_tool
def order_status(order_id: str) -> str:
    """Look up an order's shipping status."""
    return f"Order {order_id} shipped yesterday."


def auth_for(customer_id: str) -> ContextAuth:
    if customer_id not in _auths:
        _auths[customer_id] = ContextAuth(
            private_key=PRIVATE_KEY,
            consumer_key=os.environ["SF_CONSUMER_KEY"],
            subject=os.environ["SF_INTEGRATION_USER"],
            login_url=os.environ["SF_LOGIN_HOST"],           # e.g. acme.my.salesforce.com
            aid=AGENT_ID,
            xid=customer_id,
        )
    return _auths[customer_id]


async def handle_turn(sid: str, customer_id: str, text: str) -> str:
    auth = auth_for(customer_id)
    agent = Agent(
        name="support",
        instructions=adapter.instructions_provider(
            base="You are a helpful support agent.", session_id=sid, auth=auth,
        ),
        tools=[*adapter.default_tools(sid, valid_pack_ids=PACK_IDS, auth=auth), order_status],
    )
    hooks = adapter.run_hooks(sid, user_input=text, auth=auth)
    try:
        history = _histories.setdefault(sid, SQLiteSession(sid))   # same history for every turn of sid
        result = await Runner.run(agent, text, hooks=hooks, session=history)
    finally:
        await hooks.flush()
    return result.final_output


async def main() -> None:
    try:
        print(await handle_turn("conv-1", "cust-42", "Where's order A-1001?"))
        print(await handle_turn("conv-1", "cust-42", "What did I just ask about?"))
        await adapter.end_session("conv-1")
        _histories.pop("conv-1", None)
        await adapter.release(_auths.pop("cust-42"))
    finally:
        await adapter.close()


asyncio.run(main())
```

## Constructor options

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered Beacon agent id |
| `dataspace` | `CDP_DATASPACE` or `"default"` | Beacon dataspace |
| `context_mode` | `"auto"` | `"auto"` seeds context once per conversation. `"manual"` never seeds. |
| `context_pack_catalog_ttl_s` | `None` | Seconds to reuse the pack catalog mid-session (`0` = every turn) |
| `use_async` | `True` | Leave on. With `False`, `instructions_provider`, `run_hooks` and the pack tool don't work. |
| `owner_type`, `agent_participant_variable` | from auth / defaults | Overrides |

## Variations

- **Batch ingest without hooks:** after a run, call `await adapter.push(sid,
  items=result.to_input_list(), auth=auth)`.
- **Read context directly:** `await adapter.get_context(sid, auth=auth)`.
- **Pack tool alone:** `make_get_context_pack_tool(valid_pack_ids, sid, *,
  auth, param_defaults, timeout)`.

## Gotchas

- Pass the user message as `run_hooks(sid, user_input=text, auth=auth)`. Don't push it
  separately, or it is recorded twice.
- Create the hooks fresh for every run. One `run_hooks` gives one POST and one
  `interaction_id` per turn.
- `valid_pack_ids` is pinned once per adapter. A different list later raises
  `RuntimeError`. The list is only a fallback until the first non-empty server
  catalog, not a filter.

## Go-live checklist

- [ ] `openai-agents >= 0.3` is installed. `use_async=True` (the default).
- [ ] The user's `auth=` is passed to `instructions_provider`, `default_tools`
      and `run_hooks`. One owner per `session_id`.
- [ ] `hooks.flush()` is called in a `finally` after every run.
- [ ] `end_session` on conversation end, `release(auth)` on logout, and
      `close()` on shutdown.

Full reference: [API_REFERENCE.md §6](../API_REFERENCE.md#6-openai-agents-sdk-adapter)
