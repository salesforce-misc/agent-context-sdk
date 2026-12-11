# Microsoft Foundry integration (`FoundryAdapter`)

Gives a Microsoft Agent Framework (Foundry) agent the customer's context
across conversations. Call `adapter.run(agent, text, session=, auth=)` instead of
`agent.run(text, session=session)`. The adapter seeds context, adds both tools, runs the turn,
ingests it, and returns the turn's records.

| | |
|---|---|
| Install | `pip install agent-context-sdk agent-framework-foundry azure-identity` |
| Import | `from agentic_context import FoundryAdapter` |
| You need | A Beacon-registered `agent_id` and a per-user auth ([AUTH.md](../AUTH.md)) |
| Context modes | None to choose: context is always seeded once per `session_id` |
| Ingest cadence | At the end of every turn |

## How it fits together

```mermaid
flowchart LR
    R["adapter.run(agent, text, session, auth)"] --> P[context provider<br/>seed context + pack catalog]
    P --> A[your Agent]
    A <--> T[recall_customer_context<br/>get_context_pack]
    A --> I[ingest turn] --> O[returns list of Record]
```

## Steps

### 1. Create the adapter (once, at startup)

```python
from agentic_context import FoundryAdapter

adapter = FoundryAdapter(agent_id="support-bot", dataspace="default")   # no CDP_DATASPACE lookup
```

### 2. Get the user's auth

Build one auth per user and reuse it. See [AUTH.md](../AUTH.md).

### 3. Build your agent as usual

```python
from agent_framework import Agent
from agent_framework_foundry import FoundryChatClient   # reads FOUNDRY_PROJECT_ENDPOINT / FOUNDRY_MODEL
from azure.identity import AzureCliCredential           # uses your `az login` session

agent = Agent(FoundryChatClient(credential=AzureCliCredential()), instructions="You are a helpful support agent.")
```

`FoundryChatClient` needs an Azure credential. `AzureCliCredential` uses your
`az login` session; in production use `DefaultAzureCredential` or a managed
identity.

There's no wiring step: `run()` and `stream()` add the context provider and
tools for each turn.

### 4. Run a turn

```python
from agent_framework import AgentSession

session = AgentSession(session_id=sid)        # one per conversation
records = await adapter.run(agent, user_text, session=session, auth=auth)
reply = next(r.content for r in reversed(records) if r.event_type == "agent_response")
```

`run()` returns `Record`s, not the model's reply object. The reply is the
`agent_response` record's `content`. Use `stream()` to yield records as they
arrive.

### 5. Clean up

```python
await adapter.end_session(sid)
await adapter.release(auth)
await adapter.close()
```

## Integration example: returning customer across two sessions

Set `SF_PRIVATE_KEY_FILE`, `SF_CONSUMER_KEY`, `SF_INTEGRATION_USER` and
`SF_LOGIN_HOST` first ([what they are](../AUTH.md#build-one-per-customer)).
`AGENT_ID` must be the agent id registered for your org.

```python
import asyncio
import os
from pathlib import Path

from agent_framework import Agent, AgentSession
from agent_framework_foundry import FoundryChatClient
from azure.identity import AzureCliCredential
from agentic_context import ContextAuth, FoundryAdapter

AGENT_ID = "support-bot"
PRIVATE_KEY = Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text()   # load from your secret store


def auth_for(customer_id: str) -> ContextAuth:
    return ContextAuth(
        private_key=PRIVATE_KEY,
        consumer_key=os.environ["SF_CONSUMER_KEY"],
        subject=os.environ["SF_INTEGRATION_USER"],
        login_url=os.environ["SF_LOGIN_HOST"],           # e.g. acme.my.salesforce.com
        aid=AGENT_ID,
        xid=customer_id,
    )


def reply_of(records) -> str:
    return next(r.content for r in reversed(records) if r.event_type == "agent_response")


async def main() -> None:
    adapter = FoundryAdapter(agent_id=AGENT_ID)
    agent = Agent(FoundryChatClient(credential=AzureCliCredential()), instructions="You are a helpful support agent.")
    alice = auth_for("alice@example.com")
    try:
        s1 = AgentSession(session_id="ses-1")
        print(reply_of(await adapter.run(agent, "I'm on Pro and have a billing issue", session=s1, auth=alice)))
        await adapter.end_session("ses-1")
        await asyncio.sleep(30)   # newly ingested turns take about 30 seconds to become readable

        s2 = AgentSession(session_id="ses-2")          # new conversation, same owner
        print(reply_of(await adapter.run(agent, "What did we talk about last time?", session=s2, auth=alice)))
        await adapter.end_session("ses-2")
        await adapter.release(alice)
    finally:
        await adapter.close()


asyncio.run(main())
```

## Constructor options

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered Beacon agent id |
| `dataspace` | `"default"` | Beacon dataspace. **Not** read from `CDP_DATASPACE`. |
| `context_pack_catalog_ttl_s` | `None` | Seconds to reuse the pack catalog mid-session (`0` = every turn) |
| `owner_type`, `agent_participant_variable` | from auth / `"MicrosoftAgentFramework"` | Overrides |

Not available here: `context_mode`, `http_observer`, `callbacks`.

## Variations

- **Call `agent.run()` yourself:** attach the provider with
  `Agent(FoundryChatClient(credential=AzureCliCredential()), instructions="You are a helpful support agent.", context_providers=[adapter.context_provider()])`.
  Before each session's turn, call `await adapter.bind_auth(session_id, auth)`.
- **Hand-built tools:** `adapter.default_tools(session_id, auth=auth)`, or
  `make_get_context_pack_tool(session_id, valid_pack_ids=["PlanRules"],
  param_defaults={"region": "EMEA"}, auth=auth)`. On Foundry, `valid_pack_ids` **replaces**
  the catalog. A hand-built tool applies only where you wire it yourself.
- **Read context or history:** `await adapter.get_context(session_id,
  auth=auth)` and `adapter.snapshot(session_id, auth=auth)`.

## Gotchas

- Every call needs an explicit `session_id`. There's no "latest session"
  fallback.
- Don't run two turns on the same `session_id` at the same time.
- `dataspace` must be passed explicitly if it isn't `"default"`.

## Go-live checklist

- [ ] `agent-framework-foundry` and `azure-identity` are installed, and the
  process has an Azure credential. `agent_id` matches the registered
      agent.
- [ ] A new `AgentSession` with a unique `session_id` for each conversation.
- [ ] The user's `auth=` is passed to `run` / `stream` (or `bind_auth` before a
      direct `agent.run()`).
- [ ] `end_session` on conversation end, `release(auth)` on logout, and
      `close()` on shutdown.

Full reference: [API_REFERENCE.md §7](../API_REFERENCE.md#7-microsoft-foundry-adapter)
