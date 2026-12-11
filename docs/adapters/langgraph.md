# LangGraph integration (`LangGraphAdapter`)

Gives a LangGraph agent the customer's context across conversations. Hand the adapter your
graph, or a builder that receives the SDK tools. Then call
`adapter.run(text, session_id=, auth=)` once per turn. The adapter injects
context, drives the graph, and ingests the turn.

| | |
|---|---|
| Install | `pip install agent-context-sdk langgraph langchain-core` (plus a model package, e.g. `langchain-anthropic`) |
| Import | `from agentic_context import LangGraphAdapter` |
| You need | A Beacon-registered `agent_id` and a per-user auth ([AUTH.md](../AUTH.md)) |
| Context modes | `"auto"` (default), `"per-turn"`, `"manual"` |
| Ingest cadence | One background POST per turn (or one per session with snapshot) |

## How it fits together

```mermaid
flowchart LR
    R["adapter.run(text, session_id, auth)"] --> S[inject context<br/>SystemMessage]
    S --> G[your graph<br/>thread_id = session_id]
    G <--> T[recall_customer_context<br/>get_context_pack]
    G --> I[ingest turn records]
```

## Steps

### 1. Create the adapter (once, at startup)

Pass a **builder** `(sdk_tools) -> compiled graph`, so you can bind the SDK
tools into your model:

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from agentic_context import LangGraphAdapter

def build_graph(sdk_tools):
    return create_react_agent(llm, [*sdk_tools, *my_tools], checkpointer=MemorySaver())

adapter = LangGraphAdapter(graph=build_graph, agent_id="support-bot")
```

The builder must be a plain `def` that returns a compiled graph. You can also
pass an already-compiled graph if it doesn't use the SDK tools.

### 2. Get the user's auth

Build one auth per user and reuse it. See [AUTH.md](../AUTH.md).

### 3. Open the adapter

```python
async with adapter:          # or call await adapter.close() at shutdown
    await serve_requests(adapter)   # your app runs here; steps 4 and 5 happen inside
```

There's no separate wiring step: the builder already bound the tools, and
`run()` injects the context.

### 4. Run a turn

```python
records = await adapter.run(user_text, session_id=sid, auth=auth)
reply = next(r.content for r in reversed(records) if r.event_type == "agent_response")
```

To push text to your UI as it arrives, use `stream()`. The records it yields
have already been ingested:

```python
async for record in adapter.stream({"messages": [("human", user_text)]}, sid, auth=auth):
    if record.event_type == "agent_response":
        send_to_client(record.content)
```

### 5. Clean up

```python
await adapter.end_session(sid)
await adapter.release(auth)
# leaving `async with adapter:` closes everything
```

## Integration example: ReAct agent with a business tool

Set `SF_PRIVATE_KEY_FILE`, `SF_CONSUMER_KEY`, `SF_INTEGRATION_USER` and
`SF_LOGIN_HOST` first ([what they are](../AUTH.md#build-one-per-customer)).
`AGENT_ID` must be the agent id registered for your org.

```python
import asyncio
import os
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from agentic_context import ContextAuth, LangGraphAdapter

AGENT_ID = "support-bot"
PRIVATE_KEY = Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text()   # load from your secret store
llm = ChatAnthropic(model="claude-sonnet-4-5")   # any tool-calling LangChain chat model works


@tool
def order_status(order_id: str) -> str:
    """Look up an order's shipping status."""
    return f"Order {order_id} shipped yesterday."


def build_graph(sdk_tools):
    return create_react_agent(llm, [*sdk_tools, order_status], checkpointer=MemorySaver())


def auth_for(customer_id: str) -> ContextAuth:
    return ContextAuth(
        private_key=PRIVATE_KEY,
        consumer_key=os.environ["SF_CONSUMER_KEY"],
        subject=os.environ["SF_INTEGRATION_USER"],
        login_url=os.environ["SF_LOGIN_HOST"],           # e.g. acme.my.salesforce.com
        aid=AGENT_ID,
        xid=customer_id,
    )


async def main() -> None:
    auth = auth_for("cust-42")
    async with LangGraphAdapter(graph=build_graph, agent_id=AGENT_ID) as adapter:
        for text in ["Hi, where's order A-1001?", "Thanks. What did I just ask about?"]:
            records = await adapter.run(text, session_id="ses-1", auth=auth)
            print(next(r.content for r in reversed(records) if r.event_type == "agent_response"))
        await adapter.end_session("ses-1")
        await adapter.release(auth)


asyncio.run(main())
```

## Constructor options

| Kwarg | Default | Purpose |
|---|---|---|
| `graph` | required | Compiled graph, or builder `(sdk_tools) -> compiled graph` |
| `agent_id` | required | Registered Beacon agent id |
| `context_mode` | `"auto"` | `"auto"` seeds once per session. `"per-turn"` seeds every turn. `"manual"` never seeds. |
| `dataspace` | `CDP_DATASPACE` or `"default"` | Beacon dataspace |
| `context_pack_catalog_ttl_s` | `None` | Seconds to reuse the pack catalog mid-session (`0` = every turn) |
| `ingestion_callbacks` | `None` | `IngestionCallbacks` with `on_success`, `on_retry` and `on_error` per batch |
| `on_session_start`, `on_session_end`, `on_turn_start`, `on_tool_start`, `on_tool_end`, `on_error` | `None` | Observation hooks. Exceptions in them are logged, never raised. |
| `reasoning_classifier` | `None` | Classifies text next to tool calls as reasoning or reply |
| `context_header`, `context_message_id`, `context_dedupe`, `context_rank_urgent` | see reference | Shape the injected context message |

## Variations

- **Snapshot (end of session):** run your graph yourself, then call
  `records = adapter.snapshot(sid)` and `await adapter.ingest(records,
  auth=auth)`. That's one `add_entries` call however many turns there were.
  Re-running it writes duplicates.
- **Snapshot from another process:** compile the graph in both processes with
  the same durable checkpointer (Postgres or SQLite), then snapshot in the
  ingesting process.
- **Custom fetch cadence** (time decay, topic shift): use
  `context_mode="manual"` with `make_context_node` and a `ContextPolicy` such as
  `TimeDecayPolicy` or `TopicShiftPolicy`.
  See [API_REFERENCE.md §4.10](../API_REFERENCE.md#410-context-policies).
- **Context packs with a fallback list or fixed params:** use
  `make_get_context_pack_tool(valid_pack_ids, *, param_defaults, timeout)`.
  `valid_pack_ids` is only a fallback until the first non-empty catalog.

## Gotchas

- `"auto"` mode needs a checkpointer. Without one, use `"per-turn"`.
- Tool records are emitted only for real LangChain tools (`@tool` or similar).
  A plain function called inside a node produces none.
- Don't add a second pack tool next to `default_tools()`. Tool names must be
  unique.
- `run()`, `stream()` and `ingest()` raise `RuntimeError` outside
  `async with adapter:`.

## Go-live checklist

- [ ] `agent_id` matches the registered agent. The SDK tools are bound through
      the `graph=` builder.
- [ ] A checkpointer is compiled in (for `"auto"`).
- [ ] Every `run` / `stream` / `ingest` passes the real user's `auth=`. One owner
      per `session_id`.
- [ ] `end_session` on conversation end, `release(auth)` on logout, and
      `close()` on shutdown.

Full reference: [API_REFERENCE.md §4](../API_REFERENCE.md#4-langgraph-adapter)
