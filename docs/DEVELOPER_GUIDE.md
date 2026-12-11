# Agent Context SDK: Developer Guide

Start here. This page is the map: what the SDK does, how to authenticate, and
which integration guide to follow for your framework. Each framework has its own
step-by-step guide with a complete example.

| I want to | Read |
|---|---|
| Integrate with my agent framework | [§3 Pick your framework](#3-pick-your-framework) |
| Set up `ContextAuth` or `UserContextAuth` | [AUTH.md](AUTH.md) |
| Look up every parameter, method and edge case | [API_REFERENCE.md](API_REFERENCE.md) |

## Contents

1. [Before you start](#1-before-you-start)
2. [Authentication](#2-authentication)
3. [Pick your framework](#3-pick-your-framework)
4. [The integration pattern (all adapters)](#4-the-integration-pattern-all-adapters)
5. [Lifecycle rules (all adapters)](#5-lifecycle-rules-all-adapters)
6. [Context modes](#6-context-modes)
7. [Context packs](#7-context-packs)
8. [Observability and logging](#8-observability-and-logging)
9. [Troubleshooting](#9-troubleshooting)
10. [Adapter comparison](#10-adapter-comparison)

---

## 1. Before you start

### What the SDK does

An adapter connects your agent to Beacon, the Salesforce Data Cloud service
that stores agent conversations and serves customer context. It does two
things:

- **Writes:** it records every turn of the conversation (user message, agent
  reply, reasoning, tool calls) in Beacon.
- **Reads:** it gives the agent the customer's context. That context is seeded
  into the prompt and available through a `recall_customer_context` tool. The
  agent can also read server-published context packs through a
  `get_context_pack` tool.

You don't call Beacon directly. You pick an adapter, wire it into your agent,
and pass the end user's auth on each call.

### Supported frameworks

| Framework | Adapter | Import | Framework package to install |
|---|---|---|---|
| Claude Agent SDK | `ClaudeAdapter` | `from agentic_context import ClaudeAdapter` | `claude-agent-sdk` |
| LangGraph | `LangGraphAdapter` | `from agentic_context import LangGraphAdapter` | `langgraph>=0.2`, `langchain-core>=0.3` |
| Google ADK | `GoogleAdkAdapter` | `from agentic_context import GoogleAdkAdapter` | `google-adk` |
| OpenAI Agents SDK | `OpenAIAdapter` | `from agentic_context import OpenAIAdapter` | `openai-agents>=0.3` |
| Microsoft Foundry | `FoundryAdapter` | `from agentic_context import FoundryAdapter` | `agent-framework-foundry azure-identity` |

All five ship in one distribution:

```bash
pip install agent-context-sdk          # Python 3.10+
pip install <framework package>        # whichever framework you use (not pulled in automatically)
```

### What you need

| Item | Notes |
|---|---|
| **A registered `agent_id`** | The id of an agent registered in Beacon. Pass it to the adapter constructor, and pass the same value as `aid=` on every auth. An unknown id is rejected with `access_denied`. |
| **Credentials for your end users** | One of the auth types in [§2](#2-authentication) / [AUTH.md](AUTH.md). The SDK exchanges them for a Data Cloud access token and finds your Beacon URL. You never pass a URL or a token. |
| **A dataspace** | Defaults to `"default"`. Override it with `dataspace=` or the `CDP_DATASPACE` env var. Foundry ignores `CDP_DATASPACE`, so pass `dataspace=` there. |

### Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `CDP_DATASPACE` | Claude, LangGraph, ADK, OpenAI | Fallback for `dataspace=`. Defaults to `"default"`. |
| `AGENTIC_CONTEXT_SECRET_SERVER_URL` | `ApiKeyAuth` | Fallback for `secret_server_url=`. Must be `https://`. There is no default host. |
| `FAST_CONTEXT_OPEN_RETRIES` / `FAST_CONTEXT_OPEN_BACKOFF_S` | ADK only | Optional. Retries the conversation-open context read when it comes back empty (defaults `0` / `1.2`). |

Nothing else is read from the environment. `agent_id`, the owner, tokens and
`base_url` always come from your code or the token exchange.

---

## 2. Authentication

**Adapters take no credentials.** Build one adapter for the whole app and pass
the **end user's auth** on every call as `auth=`. Passing a credential to a
constructor raises `TypeError`.

| Your end user is | Use | Whose context |
|---|---|---|
| A Salesforce user who signs in | `UserContextAuth` | `auth.user_id` (their Salesforce id, e.g. `005xx000001X8UzAAK`) |
| Your own customer; your backend holds a Connected App key | `ContextAuth` | `xid=` |
| Your own customer; a platform gave you an API key | `ApiKeyAuth` | `xid=` |

```python
import os
from pathlib import Path

from agentic_context import ContextAuth, UserContextAuth

# Your own customers (server-to-server, JWT bearer)
auth = ContextAuth(
    private_key=Path(os.environ["SF_PRIVATE_KEY_FILE"]).read_text(),
    consumer_key=os.environ["SF_CONSUMER_KEY"],
    subject=os.environ["SF_INTEGRATION_USER"],       # e.g. integration@acme.com
    login_url=os.environ["SF_LOGIN_HOST"],           # e.g. acme.my.salesforce.com
    aid="support-bot",
    xid="cust-42",                                   # your customer's id
)

# A Salesforce user signing in locally (browser + PKCE)
auth = UserContextAuth.login(
    consumer_key=os.environ["SF_CONSUMER_KEY"],
    login_url="acme.my.salesforce.com",
    aid="support-bot",
)
```

Setup steps (Connected App, ECA, scopes), the backend-hosted web login flow,
token stores, and `ReauthRequired` handling are all in **[AUTH.md](AUTH.md)**.

---

## 3. Pick your framework

Each guide has the same shape: steps 1–5, a complete runnable example, options,
variations, gotchas and a go-live checklist.

| Framework | Adapter | Guide | Wiring in one line |
|---|---|---|---|
| Claude Agent SDK | `ClaudeAdapter` | [adapters/claude-agent-sdk.md](adapters/claude-agent-sdk.md) | `adapter.apply_to(options, session_id=, auth=)`, then `query()` |
| LangGraph | `LangGraphAdapter` | [adapters/langgraph.md](adapters/langgraph.md) | `LangGraphAdapter(graph=builder)`, then `await adapter.run(text, session_id=, auth=)` |
| Google ADK | `GoogleAdkAdapter` | [adapters/google-adk.md](adapters/google-adk.md) | `tools=[*adapter.default_tools()]`, `**adapter.callback_kwargs()`, `bind_auth(sid, auth)` |
| OpenAI Agents SDK | `OpenAIAdapter` | [adapters/openai-agents.md](adapters/openai-agents.md) | `instructions_provider` + `default_tools` + `run_hooks`, then `hooks.flush()` |
| Microsoft Foundry | `FoundryAdapter` | [adapters/microsoft-foundry.md](adapters/microsoft-foundry.md) | `await adapter.run(agent, text, session=, auth=)` |

---

## 4. The integration pattern (all adapters)

Every adapter guide uses the same five steps:

| Step | What you do | Where |
|---|---|---|
| 1. Install | `pip install agent-context-sdk` plus the framework package | once |
| 2. Create the adapter | For example `ClaudeAdapter(agent_id="support-bot")`. No credentials. | app startup |
| 3. Wire it into the agent | Attach the adapter's tools and hooks/callbacks | per agent or per conversation |
| 4. Run a turn | Run your agent as usual, passing `auth=` (or `bind_auth`) | per turn |
| 5. Clean up | `end_session(sid)`, then `release(auth)`, then `close()` | conversation end / logout / shutdown |

Creating Beacon conversations and sessions is lazy: the adapter does it on the
first ingest. Retries, background delivery and token refresh are built in. You
don't configure them.

---

## 5. Lifecycle rules (all adapters)

These rules apply to every adapter:

- **Reuse one auth object per user.** The adapter opens one connection per auth
  object. If you build a new auth on every request, it runs a new token exchange
  every time.
- **One session has one owner.** The first call on a `session_id` binds that
  session to its owner. A later call with another owner raises `ValueError`.
  The same user on a new auth object is fine.
- **`end_session(session_id)`** when a conversation is over. It frees the id.
- **`release(auth)`** when a user logs out. Release is final: that auth object
  is refused afterwards, including by hooks and tools built with it. A returning
  user needs a new auth.
- **`close()`** once at shutdown. It drains pending deliveries and releases
  everyone.

```mermaid
flowchart LR
    A[App start:<br/>build ONE adapter] --> B[User signs in:<br/>build ONE auth per user]
    B --> C[Each turn:<br/>wire / run with auth=]
    C --> C
    C --> D[Conversation over:<br/>end_session sid]
    D --> C
    D --> E[User logs out:<br/>release auth]
    E --> F[App shutdown:<br/>close]
```

---

## 6. Context modes

`context_mode` controls when the customer's context is put into the prompt. In
every mode the agent can still call `recall_customer_context` itself.

| Mode | Behavior | Supported by |
|---|---|---|
| `"auto"` (default) | Seeds context once, at the first turn of a conversation | Claude, LangGraph, ADK, OpenAI, Foundry (always) |
| `"per-turn"` | Seeds context every turn | LangGraph only |
| `"manual"` | Never seeds. The tools are still present, and you own retrieval. | Claude, LangGraph, ADK, OpenAI |

Start with `"auto"`. Use `"per-turn"` when freshness matters more than one
extra read per turn.

---

## 7. Context packs

A context pack is a named bundle of structured data that Beacon publishes for
your agent. The adapter fetches the pack catalog when a session opens, shows it
to the model, and gives the model a `get_context_pack` tool. If you use the
default wiring from the adapter guides, you don't need to do anything else.

**Refreshing the catalog mid-session.** Set `context_pack_catalog_ttl_s=` on
any adapter. `None` (the default) fetches only at session open; `0` fetches
every turn; `N` reuses the catalog for N seconds.

**Tool results.** The tool never raises. It returns a `status`:

| `status` | Meaning |
|---|---|
| `ok` | Success. `context` holds the pack payload. |
| `invalid_pack` | The id isn't in the allowed set. The response lists `valid_pack_ids`. |
| `pack_removed` | The pack was unpublished since the catalog was read |
| `invalid_version` | `context_pack_version` wasn't an integer |
| `version_expired` | The pack was republished. Retry with `latest_version`. The adapter updates its cache. |
| `not_ready` | The read failed, timed out, or there's no session or owner yet |

**Per-adapter differences:**

| Adapter | `make_get_context_pack_tool` arguments | What `valid_pack_ids` does |
|---|---|---|
| Claude | `(session_id, *, auth, param_defaults, timeout)` | Not accepted. The catalog always decides. |
| LangGraph, ADK | `(valid_pack_ids, *, param_defaults, timeout)` | Fallback until the first non-empty catalog |
| OpenAI | `(valid_pack_ids, session_id, *, auth, param_defaults, timeout)` | Fallback, pinned once per adapter |
| Foundry | `(session_id, *, valid_pack_ids, auth, param_defaults, timeout)` | **Replaces** the catalog |

Deep dive: [QUICKSTART.md, context packs](QUICKSTART.md) and each adapter's
context-pack section in [API_REFERENCE.md](API_REFERENCE.md).

---

## 8. Observability and logging

| Need | How |
|---|---|
| See every Beacon HTTP call (redacted, with bodies) | `http_observer=` on `ClaudeAdapter` (async mode) and `GoogleAdkAdapter` |
| Per-batch success, retry and error events | `ingestion_callbacks=` on `LangGraphAdapter` |
| Tool, turn and error events | LangGraph `on_*` hooks |
| Debug logs | See below |

```python
import logging
logging.basicConfig(level=logging.INFO)
for name in ("agentic_context", "agentic_context_claude", "agentic_context_langgraph",
             "agentic_context_adk", "agentic_context_openai", "agentic_context_foundry"):
    logging.getLogger(name).setLevel(logging.DEBUG)
```

Delivery failures are logged at `ERROR` as
`_deliver: dropping 3 record(s) after 4 attempt(s) — ` followed by the last
error.

---

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `TypeError: unexpected keyword argument 'owner_id'` (or `'auth'`, `'api_key'`, `'private_key'`) on a constructor | Adapters take no credentials | Pass `auth=` on each call |
| `ValueError` containing `auth= is required` | Call without `auth=` (ADK/Foundry: session not bound) | Pass `auth=`, or `bind_auth(session_id, auth)` |
| `ValueError: session '<id>' belongs to another owner` | Two users on one `session_id` | Use a new `session_id`, or `end_session` the old one |
| `RuntimeError` containing `was released` | Using an auth after `release(auth)` | Build a new auth for the returning user |
| `ReauthRequired` | User's refresh token rejected | Send the user back through login |
| `ValueError: login_url is outside the allowlist` | `login_url` has a scheme or path, or isn't `*.salesforce.com` | Use a bare host, e.g. `login.salesforce.com` |
| `ValueError: ApiKeyAuth requires an explicit secret_server_url` | No secret-server URL | Pass `secret_server_url=` or set the env var |
| Message contains `returned no access_token`, or `access_denied` | Unknown or unregistered `aid` | Use the exact registered `agent_id` as `aid=` |
| Persistent HTTP 401 | Token is valid but not permitted for this agent or dataspace | Ask your admin to grant the Connected App / user access |
| `get_context()` returns `None` or empty | No data yet for this owner, wrong `agent_id`, wrong owner, or an auth failure (logged as a warning) | Ingest a turn first; check `agent_id`, `xid` / user, and logs |
| Records don't appear in Beacon | Process exited before background delivery finished; wrong `agent_id` or dataspace | `await adapter.close()` before exit; check ids; enable debug logs |
| ADK: nothing recorded, no error | Session never bound | `await adapter.bind_auth(session_id, auth)` before the turn |
| `ImportError: ClaudeAdapter.apply_to() requires the Claude Agent SDK` (or the same for another adapter) | Framework package missing | `pip install` the package from [§1](#supported-frameworks) |

The full error table is in
[API_REFERENCE.md §8](API_REFERENCE.md#8-troubleshooting).

---

## 10. Adapter comparison

| | Claude | LangGraph | Google ADK | OpenAI | Foundry |
|---|---|---|---|---|---|
| Wiring entry point | `apply_to(options, session_id=, auth=)` | `graph=` builder + `run()` / `stream()` | `default_tools()` + `callback_kwargs()` | `instructions_provider` + `default_tools` + `run_hooks` | `run()` / `stream()` |
| How the user's auth arrives | `auth=` on `apply_to` | `auth=` on `run` / `stream` | `bind_auth(session_id, auth)` | `auth=` on each builder | `auth=` on `run` / `stream` |
| Ingest cadence | `Stop` hook, per turn | per turn (or snapshot) | end of each turn | one POST per run (`flush()`) | end of each turn |
| `context_mode` | auto / manual | auto / per-turn / manual | auto / manual | auto / manual | always seeds once |
| Reads `CDP_DATASPACE` | yes | yes | yes | yes | no |
| "Latest session" fallback | yes | no | outside a turn | yes | no |
| HTTP observer | yes (async) | `ingestion_callbacks` | yes | no | no |
