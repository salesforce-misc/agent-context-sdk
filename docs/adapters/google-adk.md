# Google ADK integration (`GoogleAdkAdapter`)

Gives a Google ADK `LlmAgent` the customer's context across conversations. Spread the
adapter's tools and callbacks into the agent. Before each session's turn, bind
the user with `await adapter.bind_auth(session_id, auth)`. ADK callbacks only
see the session, so binding is how the adapter knows the user.

| | |
|---|---|
| Install | `pip install agent-context-sdk google-adk` |
| Import | `from agentic_context import GoogleAdkAdapter` |
| You need | A Beacon-registered `agent_id` and a per-user auth ([AUTH.md](../AUTH.md)) |
| Context modes | `"auto"` (default), `"manual"` |
| Ingest cadence | At the end of every turn |

## How it fits together

```mermaid
flowchart LR
    B["bind_auth(session_id, auth)"] --> R[runner.run_async]
    R --> BM[before_model callback<br/>seed context + pack catalog]
    BM --> M[Gemini]
    M <--> T[recall_customer_context<br/>get_context_pack]
    M --> AM[after_model / after_tool<br/>buffer + ingest turn]
```

## Steps

### 1. Create the adapter (once, at startup)

```python
from agentic_context import GoogleAdkAdapter

adapter = GoogleAdkAdapter(agent_id="support-bot")    # no credentials
```

### 2. Wire it into the agent (once)

```python
from google.adk.agents import LlmAgent

agent = LlmAgent(
    name="support_agent",
    model="gemini-3-flash-preview",
    instruction="You are a helpful support agent.",
    tools=[*adapter.default_tools(), *my_tools],
    **adapter.callback_kwargs(),          # before/after model + before/after tool
)
```

### 3. Bind the user's auth (per session)

Build one auth per user and reuse it. See [AUTH.md](../AUTH.md).

```python
await adapter.bind_auth(session.id, auth)
```

### 4. Run a turn

```python
from google.genai import types

msg = types.Content(role="user", parts=[types.Part(text="Where is order A-1001?")])
async for event in runner.run_async(user_id=customer_id, session_id=session.id, new_message=msg):
    if event.is_final_response() and event.content:
        print("".join(part.text or "" for part in event.content.parts))
```

### 5. Clean up

```python
await adapter.end_session(session.id)
await adapter.release(auth)
await adapter.close()
```

## Integration example: support agent with two conversations

Set `SF_PRIVATE_KEY_FILE`, `SF_CONSUMER_KEY`, `SF_INTEGRATION_USER` and
`SF_LOGIN_HOST` first ([what they are](../AUTH.md#build-one-per-customer)).
`AGENT_ID` must be the agent id registered for your org.

```python
import asyncio
import os
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from agentic_context import ContextAuth, GoogleAdkAdapter

AGENT_ID = "support-bot"
PRIVATE_KEY = Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text()   # load from your secret store

adapter = GoogleAdkAdapter(agent_id=AGENT_ID)
_auths: dict[str, ContextAuth] = {}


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


agent = LlmAgent(
    name="support_agent",
    model="gemini-3-flash-preview",
    instruction="You are a helpful support agent.",
    tools=[*adapter.default_tools()],
    **adapter.callback_kwargs(),
)
sessions = InMemorySessionService()
runner = Runner(agent=agent, app_name="myapp", session_service=sessions)


async def run_conversation(customer_id: str, text: str) -> str:
    session = await sessions.create_session(app_name="myapp", user_id=customer_id)
    await adapter.bind_auth(session.id, auth_for(customer_id))
    msg = types.Content(role="user", parts=[types.Part(text=text)])
    reply = ""
    async for event in runner.run_async(user_id=customer_id, session_id=session.id, new_message=msg):
        for part in (event.content.parts or []) if event.content else []:
            reply += getattr(part, "text", "") or ""
    await adapter.end_session(session.id)
    return reply


async def main() -> None:
    try:
        print(await run_conversation("cust-alice", "I'm on the Pro plan and have a billing issue"))
        await asyncio.sleep(30)   # newly ingested turns take about 30 seconds to become readable
        print(await run_conversation("cust-alice", "What did we talk about last time?"))   # recalls session 1
    finally:
        await adapter.close()


asyncio.run(main())
```

## Constructor options

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered Beacon agent id |
| `dataspace` | `CDP_DATASPACE` or `"default"` | Beacon dataspace |
| `context_mode` | `"auto"` | `"auto"` seeds context at conversation open. `"manual"` never seeds. `"per-turn"` raises `ValueError`. |
| `context_pack_catalog_ttl_s` | `None` | Seconds to reuse the pack catalog mid-session (`0` = every model call) |
| `http_observer` | `None` | `callable(event)` for every Beacon HTTP call, redacted |
| `owner_type`, `agent_participant_variable` | from auth / `"GoogleADK"` | Overrides |

Optional: set `FAST_CONTEXT_OPEN_RETRIES` above `0` (it is `0`, off, by default)
to re-read context at conversation open when the first read comes back empty.
`FAST_CONTEXT_OPEN_BACKOFF_S` (default `1.2`) sets the wait between reads.

## Variations

- **Your own callbacks:** pass them in, for example
  `adapter.callback_kwargs(before_model=my_cb, after_tool=my_tool_cb)`. The
  adapter chains them with its own.
- **Pinned pack ids or fixed params:** replace `default_tools()` with
  `make_context_retrieval_tool()` and
  `make_get_context_pack_tool(["PlanRules", "Claims"], param_defaults={"region": "EMEA"})`.
  `valid_pack_ids` is a fallback until the first non-empty catalog.
- **Multi-agent handoff:** use one adapter, one `Runner` and one ADK session
  per agent. All of them use auths with the same `xid`. Route turns between
  Runners in your app, and the active agent sees the combined context. Don't use
  ADK `sub_agents` / `transfer_to_agent`: that merges all agents into one Beacon
  conversation. See
  [API_REFERENCE.md §5.8](../API_REFERENCE.md#58-multi-agent-handoff-one-key-per-agent).
- **Read context outside a turn:** `await adapter.get_context(auth=auth)` (the
  owner's latest session).

## Gotchas

- **A session that was never bound records and reads nothing, and no error is
  raised.** Always call `bind_auth` before the first turn.
- Take the user's identity from your authenticated layer, not from
  `session.user_id`: the ADK web UI always sends `"user"`. Never let the model
  extract identity from chat text.

## Go-live checklist

- [ ] `tools=[*adapter.default_tools()]` and `**adapter.callback_kwargs()` are
      both on the `LlmAgent`.
- [ ] Every session is bound with `bind_auth` before its turn, using the
      verified user's auth.
- [ ] One auth per user. `end_session` on conversation end, `release(auth)` on
      logout, and `close()` on shutdown.

Full reference: [API_REFERENCE.md §5](../API_REFERENCE.md#5-google-adk-adapter)
