# Claude Agent SDK integration (`ClaudeAdapter`)

Gives a Claude Agent SDK agent the customer's context across conversations. One call,
`adapter.apply_to(options, session_id=, auth=)`, installs the context tools and
the hooks that ingest each turn. Then you run `query()` as usual.

| | |
|---|---|
| Install | `pip install agent-context-sdk claude-agent-sdk` |
| Import | `from agentic_context import ClaudeAdapter` |
| You need | A Beacon-registered `agent_id` and a per-user auth ([AUTH.md](../AUTH.md)) |
| Context modes | `"auto"` (default), `"manual"` |
| Ingest cadence | `Stop` hook, one background POST per turn |

## How it fits together

```mermaid
flowchart LR
    U[User prompt] --> H1[UserPromptSubmit hook<br/>seed context + pack catalog]
    H1 --> C[Claude]
    C <--> T[MCP tools<br/>recall_customer_context<br/>get_context_pack]
    C --> H2[Stop hook<br/>ingest turn to Beacon]
```

## Steps

### 1. Create the adapter (once, at startup)

```python
from agentic_context import ClaudeAdapter

adapter = ClaudeAdapter(agent_id="support-bot")    # no credentials
```

### 2. Get the user's auth

Build one auth per user and reuse it. See [AUTH.md](../AUTH.md).

```python
auth = auth_for(user)     # UserContextAuth or ContextAuth
```

### 3. Wire it into the agent (per conversation)

```python
from claude_agent_sdk import ClaudeAgentOptions

options = adapter.apply_to(
    ClaudeAgentOptions(model="claude-sonnet-4-5", system_prompt=SYSTEM_PROMPT),
    session_id=conversation_id,
    auth=auth,
)
```

`apply_to()` returns a copy of your options with these added:

- an MCP server with `recall_customer_context` and `get_context_pack`, plus their
  `allowed_tools` entries
- the `UserPromptSubmit`, `Stop` and `PreCompact` hooks

It keeps your own tools and hooks. It doesn't touch `system_prompt`.

### 4. Run a turn

```python
from claude_agent_sdk import query

async for message in query(prompt=user_text, options=options):
    if getattr(message, "result", None):
        reply = message.result
```

### 5. Clean up

```python
await adapter.end_session(conversation_id)   # conversation over
await adapter.release(auth)                  # user logged out (final)
await adapter.close()                        # app shutdown
```

## Integration example: FastAPI chat backend

Set `SF_PRIVATE_KEY_FILE`, `SF_CONSUMER_KEY`, `SF_INTEGRATION_USER` and
`SF_LOGIN_HOST` first ([what they are](../AUTH.md#build-one-per-customer)).
`AGENT_ID` must be the agent id registered for your org.

```python
import os
from contextlib import asynccontextmanager
from pathlib import Path

from claude_agent_sdk import ClaudeAgentOptions, query
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel
from agentic_context import ClaudeAdapter, ContextAuth

AGENT_ID = "support-bot"
PRIVATE_KEY = Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text()   # load from your secret store

adapter = ClaudeAdapter(agent_id=AGENT_ID)
SYSTEM_PROMPT = "You are a helpful support agent.\n\n" + adapter.context_system_prompt_guidance()

_auths: dict[str, ContextAuth] = {}
_conversation_owner: dict[str, str] = {}   # conversation id -> customer id; use your database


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


def current_customer(x_customer_id: str = Header()) -> str:
    # Placeholder: resolve the customer from YOUR authenticated session or token.
    # Never trust an id the end user can set freely in production.
    return x_customer_id


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await adapter.close()                     # drain pending ingests on shutdown

app = FastAPI(lifespan=lifespan)


class ChatIn(BaseModel):
    conversation_id: str
    text: str


def check_owner(conversation_id: str, customer_id: str) -> None:
    """Refuse a conversation id that belongs to another customer."""
    if _conversation_owner.setdefault(conversation_id, customer_id) != customer_id:
        raise HTTPException(status_code=404)


@app.post("/chat")
async def chat(body: ChatIn, customer_id: str = Depends(current_customer)):
    check_owner(body.conversation_id, customer_id)
    options = adapter.apply_to(
        ClaudeAgentOptions(model="claude-sonnet-4-5", system_prompt=SYSTEM_PROMPT),
        session_id=body.conversation_id,
        auth=auth_for(customer_id),
    )
    reply = ""
    async for message in query(prompt=body.text, options=options):
        if getattr(message, "result", None):
            reply = message.result
    return {"reply": reply}


@app.post("/conversations/{conversation_id}/end")
async def end(conversation_id: str, customer_id: str = Depends(current_customer)):
    if _conversation_owner.get(conversation_id) != customer_id:
        raise HTTPException(status_code=404)
    await adapter.end_session(conversation_id)
    _conversation_owner.pop(conversation_id, None)


@app.post("/logout")
async def logout(customer_id: str = Depends(current_customer)):
    if (auth := _auths.pop(customer_id, None)) is not None:
        await adapter.release(auth)
```

Replace `current_customer` with your real authentication, and keep the
conversation owners in your database instead of `_conversation_owner`. Every
route that takes a conversation id checks that the signed-in customer owns it. For a local script,
swap `auth_for(customer_id)` for `UserContextAuth.login(consumer_key=,
login_url=, aid=)`.

## Constructor options

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered Beacon agent id |
| `dataspace` | `CDP_DATASPACE` or `"default"` | Beacon dataspace |
| `context_mode` | `"auto"` | `"auto"` seeds context once per conversation. `"manual"` never seeds (the tools are still present). |
| `context_pack_catalog_ttl_s` | `None` | Seconds to reuse the pack catalog before a mid-session refetch (`0` = every turn) |
| `http_observer` | `None` | `callable(event)` for every Beacon HTTP call, redacted (async mode only) |
| `use_async` | `True` | Leave on. With `False` the hooks can't be driven by `query()`. |
| `owner_type` | from auth | Override the owner type |
| `agent_participant_variable` | `AiAgentType: "ClaudeAgentSDK"` | Full override of Beacon's agent-participant block |

## Variations

- **Wire the pieces yourself:** use `adapter.hooks(session_id, auth=auth,
  existing_hooks=my_hooks)` and `adapter.mcp_server(session_id, auth=auth)`
  instead of `apply_to()`.
- **Read context directly:** `await adapter.get_context(session_id, auth=auth)`.
- **Ingest without hooks:** `await adapter.ingest(records, auth=auth)`.
- **Context packs:** the catalog comes from the `UserPromptSubmit` hook, and
  there's no `valid_pack_ids` list. `make_get_context_pack_tool(session_id, *,
  auth, param_defaults, timeout)` builds the tool alone, for a custom tool list.

## Gotchas

- `apply_to()`, `hooks()` and `mcp_server()` need `claude-agent-sdk`. Without it
  they raise `ImportError`.
- The context guidance in the system prompt is opt-in. Append
  `adapter.context_system_prompt_guidance()` to your prompt yourself.
- If one user has several conversations open, pass `session_id` explicitly to
  `get_context()` and `get_session()`. Omitting it uses that owner's latest
  session.

## Go-live checklist

- [ ] One adapter for the app. `agent_id` matches the registered agent.
- [ ] One auth per user, passed to `apply_to()`. One owner per `session_id`.
- [ ] `end_session` on conversation end, `release(auth)` on logout, and
      `close()` on shutdown.
- [ ] `await adapter.get_context(sid, auth=auth)` returns data for a user with
      history.

Full reference: [API_REFERENCE.md §3](../API_REFERENCE.md#3-claude-agent-sdk-adapter)
