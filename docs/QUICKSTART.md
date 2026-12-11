# Agentic Context SDK: Quickstart

Give your agent the customer's context in every conversation: facts,
preferences, past conversations, memories and structured data your org
publishes. The SDK stores every turn in Beacon (the Salesforce Data Cloud
service that stores agent conversations and serves customer context) and feeds
the customer's context back to the agent on the next conversation.

This page gets one agent working end to end. For step-by-step guides per
framework, see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md). Every parameter and
method is in [API_REFERENCE.md](API_REFERENCE.md).

## Install

```bash
pip install agent-context-sdk
```

Requires Python 3.10+. All five adapters ship in this one package, but the
agent frameworks themselves are not bundled. Install the one your agent runs on:

| Framework | Adapter | Also install |
|---|---|---|
| Claude Agent SDK | `ClaudeAdapter` | `claude-agent-sdk` |
| LangGraph | `LangGraphAdapter` | `langgraph langchain-core`, plus a model package such as `langchain-anthropic` |
| Google ADK | `GoogleAdkAdapter` | `google-adk` |
| OpenAI Agents SDK | `OpenAIAdapter` | `"openai-agents>=0.3"` |
| Microsoft Foundry | `FoundryAdapter` | `agent-framework-foundry azure-identity` |

Every adapter imports from the top-level package, for example
`from agentic_context import ClaudeAdapter`.

### Check the installed version

The adapters ship in the same package as the core, so they always share its
version. To see which version you have:

```bash
pip show agent-context-sdk
```

Or from Python, for example to log it at startup:

```python
import agentic_context

print(agentic_context.__version__)  # e.g. 0.9.0
```

Each adapter module reports the same value, so
`agentic_context_claude.__version__` (or `agentic_context_langgraph`,
`agentic_context_adk`, `agentic_context_openai`, `agentic_context_foundry`)
always equals `agentic_context.__version__`. Include it when you report an
issue, and compare it with the [CHANGELOG](../CHANGELOG.md) to see what your
version contains.

## Credentials

The SDK signs in through a Salesforce Connected App. Adapters hold no
credentials: you build one auth object per user and pass it on each call as
`auth=`. The auth also decides whose context is read and written (the owner).
Pick the auth that matches who your end users are:

| Your end users | Auth | Owner |
|---|---|---|
| Your customers, served by your backend | `ContextAuth` (Option A) | the `xid` you pass, for example `"cust-42"` |
| Salesforce users who sign in to your app | `UserContextAuth` (Option B) | the user's Salesforce id, for example `"005xx000001X8UzAAK"` |

Both options give you a `my_auth.py` with the same `AGENT_ID` and `auth_for()`.
Every example below imports it, so the examples work unchanged with either one.

### Option A: `ContextAuth` (your backend acts for your customers)

Setup in Salesforce is described in
[AUTH.md §3](AUTH.md#3-contextauth-connected-app-acting-for-your-customers).
Save this as `my_auth.py`:

```python
# my_auth.py
import os
from pathlib import Path

from agentic_context import ContextAuth

AGENT_ID = "support-bot"   # the agent id registered for your org
PRIVATE_KEY = Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text()   # or load from your secret store

_auths: dict[str, ContextAuth] = {}


def auth_for(customer_id: str) -> ContextAuth:
    """One auth per customer, reused for all of that customer's conversations."""
    if customer_id not in _auths:
        _auths[customer_id] = ContextAuth(
            private_key=PRIVATE_KEY,
            consumer_key=os.environ["SF_CONSUMER_KEY"],
            subject=os.environ["SF_INTEGRATION_USER"],   # the Connected App's integration user
            login_url=os.environ["SF_LOGIN_HOST"],       # e.g. acme.my.salesforce.com
            aid=AGENT_ID,
            xid=customer_id,                             # your id for the customer; owns the context
        )
    return _auths[customer_id]
```

The four `SF_*` variables are your app's settings. The SDK doesn't read them
itself.

- **`xid` decides whose context is read and written.** Take the customer id
  from your app's authenticated session, never from chat text.
- **Reuse one auth per customer.** Each new auth object runs a new token
  exchange.

### Option B: `UserContextAuth` (signed-in Salesforce users)

Calls run as the signed-in user, so data access and audit follow that user's
Salesforce identity. For a script, notebook or desktop app, `login()` signs the
user in through the browser. The Connected App needs the callback URL
`http://localhost:53682/callback`, the web-server flow with "Require secret"
off, and the scopes `api refresh_token cdp_ingest_api`
([AUTH.md §4.1](AUTH.md#41-local-sign-in)).

Save this as `my_auth.py` instead:

```python
# my_auth.py
import os

from agentic_context import UserContextAuth

AGENT_ID = "support-bot"   # the agent id registered for your org

_auth: UserContextAuth | None = None


def auth_for(user_key: str) -> UserContextAuth:
    """Signs the user in once and reuses the auth for the rest of the process.

    With local sign-in there is one user per process, so user_key is unused:
    the owner is always the signed-in user.
    """
    global _auth
    if _auth is None:
        _auth = UserContextAuth.login(
            consumer_key=os.environ["SF_CONSUMER_KEY"],
            login_url=os.environ["SF_LOGIN_HOST"],   # e.g. acme.my.salesforce.com
            aid=AGENT_ID,
        )
        print("signed in as", _auth.user_id)       # e.g. 005xx000001X8UzAAK
    return _auth
```

- `login()` opens the browser and waits up to 5 minutes for the sign-in to
  finish. Pass `port=` if `53682` is taken, and register the matching callback
  URL.
- The refresh token lives only in this process. To keep it across runs, pass
  `on_refresh_token=` and save each new token.
- A `ReauthRequired` error from any call means the user's grant is gone
  (expired, revoked or deactivated). Send them through sign-in again.
- **Web apps and chat backends** host their own sign-in with
  `UserContextAuth.authorization_request()` and `aredeem_code()`, and keep one
  auth per signed-in user. Don't use `login()` on a server. See
  [AUTH.md §4.2](AUTH.md#42-backend-hosted-sign-in).

## Manage your agent context

Pick your framework. Note each example is a complete script that uses `my_auth.py` 
for auth related routines.

### Claude Agent SDK

```python
import asyncio

from claude_agent_sdk import ClaudeAgentOptions, query
from agentic_context import ClaudeAdapter
from my_auth import AGENT_ID, auth_for

adapter = ClaudeAdapter(agent_id=AGENT_ID)   # one per app, shared by every customer


async def chat(session_id: str, customer_id: str, text: str) -> str:
    options = adapter.apply_to(
        ClaudeAgentOptions(model="claude-sonnet-4-5", system_prompt="You are a helpful support agent."),
        session_id=session_id,
        auth=auth_for(customer_id),
    )
    reply = ""
    async for message in query(prompt=text, options=options):
        if getattr(message, "result", None):
            reply = message.result
    return reply


async def main() -> None:
    try:
        print(await chat("ses-1", "cust-42", "I'm on the Pro plan and my invoice looks wrong."))
        await adapter.end_session("ses-1")
        await asyncio.sleep(30)   # newly ingested turns take about 30 seconds to become readable
        # A new conversation for the same customer recalls the first one.
        print(await chat("ses-2", "cust-42", "What did we talk about last time?"))
    finally:
        await adapter.close()   # waits for pending ingests


asyncio.run(main())
```

What happens:

1. `apply_to` adds two tools (`recall_customer_context` and
   `get_context_pack`) and the hooks that read context and ingest each turn.
   Your own prompt, tools and hooks are kept.
2. On the first turn of `ses-2`, the customer's context from earlier
   conversations is attached to the prompt.
3. After each turn, the turn is ingested in the background.

The 30-second pause is there because newly ingested turns take about that
long to become readable. A real app doesn't need it: customers don't come back
that quickly.

Guide: [adapters/claude-agent-sdk.md](adapters/claude-agent-sdk.md).

### LangGraph

```python
import asyncio

from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from agentic_context import LangGraphAdapter
from my_auth import AGENT_ID, auth_for


def build_graph(sdk_tools):
    # The adapter calls this once with its tools. Add your own tools to the list.
    llm = ChatAnthropic(model="claude-sonnet-4-5")
    return create_react_agent(llm, [*sdk_tools], checkpointer=MemorySaver())


async def main() -> None:
    auth = auth_for("cust-42")
    async with LangGraphAdapter(graph=build_graph, agent_id=AGENT_ID) as adapter:
        records = await adapter.run("Where is order A-1001?", session_id="ses-1", auth=auth)
        print(next(r.content for r in reversed(records) if r.event_type == "agent_response"))
        await adapter.end_session("ses-1")


asyncio.run(main())
```

Guide: [adapters/langgraph.md](adapters/langgraph.md).

### Google ADK

```python
import asyncio

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from agentic_context import GoogleAdkAdapter
from my_auth import AGENT_ID, auth_for

adapter = GoogleAdkAdapter(agent_id=AGENT_ID)
agent = LlmAgent(
    name="support_agent",
    model="gemini-3-flash-preview",
    instruction="You are a helpful support agent.",
    tools=[*adapter.default_tools()],
    **adapter.callback_kwargs(),
)
sessions = InMemorySessionService()
runner = Runner(agent=agent, app_name="myapp", session_service=sessions)


async def main() -> None:
    try:
        session = await sessions.create_session(app_name="myapp", user_id="cust-42")
        await adapter.bind_auth(session.id, auth_for("cust-42"))   # before the session's first turn
        msg = types.Content(role="user", parts=[types.Part(text="Where is order A-1001?")])
        async for event in runner.run_async(user_id="cust-42", session_id=session.id, new_message=msg):
            if event.is_final_response() and event.content:
                print("".join(part.text or "" for part in event.content.parts))
        await adapter.end_session(session.id)
    finally:
        await adapter.close()


asyncio.run(main())
```

ADK callbacks don't receive `auth=`, so bind each session with `bind_auth`
before its first turn. An unbound session records nothing.

Guide: [adapters/google-adk.md](adapters/google-adk.md).

### OpenAI Agents SDK

```python
import asyncio

from agents import Agent, Runner
from agentic_context import OpenAIAdapter
from my_auth import AGENT_ID, auth_for

adapter = OpenAIAdapter(agent_id=AGENT_ID)


async def chat(session_id: str, customer_id: str, text: str) -> str:
    auth = auth_for(customer_id)
    agent = Agent(
        name="support",
        model="gpt-4.1",
        instructions=adapter.instructions_provider(
            base="You are a helpful support agent.", session_id=session_id, auth=auth,
        ),
        tools=[*adapter.default_tools(session_id, auth=auth)],
    )
    hooks = adapter.run_hooks(session_id, user_input=text, auth=auth)   # new hooks for every run
    try:
        result = await Runner.run(agent, text, hooks=hooks)
    finally:
        await hooks.flush()   # posts the turn even if the run failed
    return result.final_output


async def main() -> None:
    try:
        print(await chat("ses-1", "cust-42", "Where is order A-1001?"))
        await adapter.end_session("ses-1")
    finally:
        await adapter.close()


asyncio.run(main())
```

Guide: [adapters/openai-agents.md](adapters/openai-agents.md).

### Microsoft Foundry

```python
import asyncio

from agent_framework import Agent, AgentSession
from agent_framework_foundry import FoundryChatClient   # reads FOUNDRY_PROJECT_ENDPOINT and FOUNDRY_MODEL
from azure.identity import AzureCliCredential           # uses your `az login` session
from agentic_context import FoundryAdapter
from my_auth import AGENT_ID, auth_for


async def main() -> None:
    adapter = FoundryAdapter(agent_id=AGENT_ID)
    agent = Agent(FoundryChatClient(credential=AzureCliCredential()), instructions="You are a helpful support agent.")
    session = AgentSession(session_id="ses-1")
    try:
        records = await adapter.run(agent, "Where is order A-1001?", session=session, auth=auth_for("cust-42"))
        print(next(r.content for r in reversed(records) if r.event_type == "agent_response"))
        await adapter.end_session("ses-1")
    finally:
        await adapter.close()


asyncio.run(main())
```

Sign in to Azure with `az login` first, or pass any other Azure credential.
Foundry doesn't read `CDP_DATASPACE`. Pass `dataspace=` if yours isn't
`"default"`.

Guide: [adapters/microsoft-foundry.md](adapters/microsoft-foundry.md).

## Manage your agent context without SDK: `AgentContextClient`

If your agent doesn't run on one of the five frameworks above, or you want to
decide exactly when each ingest and read happens, call `AgentContextClient`
directly. Your code makes three lifecycle calls, and the model gets two tools:

| Call | Made by | When |
|---|---|---|
| `start_conversation` | Your code | Once, before the first model call |
| `ingest_customer_message` | Your code | Each turn, before the model runs |
| `ingest_agent_message` | Your code | Each turn, after the model's final reply |
| `ace_get_context`, `ace_get_context_pack` | The model, through `call_tool` | When it needs the customer's context or a context pack |

This example uses the Anthropic Messages API as the model loop
(`pip install anthropic`, with `ANTHROPIC_API_KEY` set). Any model that
supports tool calls works the same way.

```python
import json

import anthropic
from agentic_context import AgentContextClient
from my_auth import AGENT_ID, auth_for

model = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
ace = AgentContextClient()      # one instance per end user


def run_tool(name: str, args: dict) -> str:
    try:
        return json.dumps(ace.call_tool(name, args), default=str)
    except (ValueError, RuntimeError) as e:   # a bad tool call: tell the model
        return json.dumps({"status": "error", "message": str(e)})


def chat(text: str, system: str, tools: list[dict], history: list[dict]) -> str:
    ace.ingest_customer_message(text)
    history.append({"role": "user", "content": text})
    while True:
        response = model.messages.create(
            model="claude-sonnet-4-5", max_tokens=1024,
            system=system, tools=tools, messages=history,
        )
        history.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            break
        history.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": block.id, "content": run_tool(block.name, block.input)}
            for block in response.content if block.type == "tool_use"
        ]})
    reply = "".join(block.text for block in response.content if block.type == "text")
    if reply.strip():
        ace.ingest_agent_message(reply)
    return reply


def main() -> None:
    try:
        opened = ace.start_conversation(
            "ses-1", title="support chat", auth=auth_for("cust-42"), agent_id=AGENT_ID,
        )
        system = "You are a helpful support agent.\n\n" + opened["system_prompt_suffix"]
        tools = [
            {"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
            for s in ace.tool_specs()
        ]
        history: list[dict] = []
        print(chat("I'm on the Pro plan and my invoice looks wrong.", system, tools, history))
        print(chat("Which plan did I say I'm on?", system, tools, history))
    finally:
        ace.reset()   # local cleanup only; the conversation can be resumed later


main()
```

- **The methods are synchronous.** In an async app, call them with
  `await asyncio.to_thread(ace.ingest_customer_message, text)` so the event
  loop isn't blocked.
- **Only messages are ingested.** Tool calls and intermediate model steps are
  not.
- **One instance serves one end user.** Build one per user, or call `reset()`
  before reusing it for another. Don't run its calls from several threads at
  once.
- `start_conversation` returns the customer's context as `opened["context"]`.
  Add it to the prompt if you want it in front of the model from the first turn.

Full reference, error handling and wiring patterns (hooks with an MCP server,
or graph nodes): [AGENT_CONTEXT_CLIENT.md](AGENT_CONTEXT_CLIENT.md).

## Context packs

A context pack is a named bundle of structured data, such as a plan's coverage
rules or a customer's open claims, that the agent fetches when it needs it.
Every example above already offers packs. With an adapter, the
`get_context_pack` tool is part of the default wiring, and the adapter adds the
list of available packs and a short instruction to the prompt. With
`AgentContextClient`, the `ace_get_context_pack` tool and
`system_prompt_suffix` do the same. You don't need to add anything.

Status values, fixed parameters and versioning are in
[API_REFERENCE.md §2.6](API_REFERENCE.md#26-context-packs-all-adapters).

## Lifecycle in one paragraph

Build one adapter per agent at startup and share it across customers. One
`session_id` is one conversation and belongs to one customer. Reusing a
`session_id` continues that conversation, and a new one still recalls the
earlier ones. Call `end_session(session_id)` when a conversation ends,
`release(auth)` when a customer is done (it is final), and `close()` at
shutdown. Details: [API_REFERENCE.md §2.4](API_REFERENCE.md#24-lifecycle-rules-all-adapters).

## Next steps

- Step-by-step integration per framework: [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) and [adapters/](adapters/)
- Connected App setup, signed-in users and token stores: [AUTH.md](AUTH.md)
- Every parameter and method, limits and troubleshooting: [API_REFERENCE.md](API_REFERENCE.md)
- Full `AgentContextClient` reference, for runtimes without an adapter: [AGENT_CONTEXT_CLIENT.md](AGENT_CONTEXT_CLIENT.md)
