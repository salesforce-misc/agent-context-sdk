# Agentic Context SDK: API reference

This is the complete reference for every public adapter: constructor options,
method signatures, tool schemas, return shapes and error messages. To get an
agent running, start with the guide for your framework in
[docs/adapters/](adapters/) and the [authentication guide](AUTH.md). Use this
page when you need the exact behavior of one call.

Throughout this page, **Beacon** is the Salesforce Data Cloud service that
stores agent conversations and serves customer context. The SDK talks to it for you.

## Table of contents

1. [Introduction](#1-introduction)
2. [Prerequisites](#2-prerequisites)
3. [Claude Agent SDK adapter](#3-claude-agent-sdk-adapter)
4. [LangGraph adapter](#4-langgraph-adapter)
5. [Google ADK adapter](#5-google-adk-adapter)
6. [OpenAI Agents SDK adapter](#6-openai-agents-sdk-adapter)
7. [Microsoft Foundry adapter](#7-microsoft-foundry-adapter)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Introduction

The package is `agent-context-sdk`, imported as `agentic_context`. It needs
Python 3.10 or later. Its runtime dependencies are `pydantic`, `requests`,
`httpx` and `cryptography`. Framework SDKs are **not** dependencies: install the
one you use.

| Adapter | Framework | Install the framework with | Default `AiAgentType` |
|---|---|---|---|
| `ClaudeAdapter` | Claude Agent SDK | `pip install claude-agent-sdk` | `"ClaudeAgentSDK"` |
| `LangGraphAdapter` | LangGraph | `pip install langgraph langchain-core` | `"LangGraph"` |
| `GoogleAdkAdapter` | Google ADK | `pip install google-adk` | `"GoogleADK"` |
| `OpenAIAdapter` | OpenAI Agents SDK | `pip install "openai-agents>=0.3"` | `"OpenAI"` |
| `FoundryAdapter` | Microsoft Agent Framework (Foundry) | `pip install agent-framework-foundry azure-identity` | `"MicrosoftAgentFramework"` |

All five adapters and all auth classes import from the top-level package:

```python
from agentic_context import (
    ApiKeyAuth, ContextAuth, UserContextAuth,
    ClaudeAdapter, FoundryAdapter, GoogleAdkAdapter, LangGraphAdapter, OpenAIAdapter,
)
```

Adapters are loaded lazily, so importing one doesn't import the others'
frameworks.

**If the framework SDK is missing:**

| Adapter | What happens |
|---|---|
| `LangGraphAdapter` | The import fails: `ImportError: LangGraphAdapter requires its framework SDK, which is not installed. Install it with: pip install langgraph langchain-core` |
| Claude, ADK, OpenAI, Foundry | The constructor succeeds with a `UserWarning`. The first method that needs the framework raises `ImportError` naming the `pip install` command. |

---

## 2. Prerequisites

### What you need

| Item | Where it comes from |
|---|---|
| A registered `agent_id` | Your Salesforce admin registers the agent in Data Cloud. Use the exact id (case sensitive). |
| A per-user auth object | `UserContextAuth`, `ContextAuth` or `ApiKeyAuth`. See [AUTH.md](AUTH.md). |
| The framework SDK | See the table in [§1](#1-introduction). |

The token and the Data Cloud endpoint always come from the auth's token
exchange. You never configure a base URL.

### 2.1 Auth types at a glance

Adapters take **no credentials**. You build one auth object per user and pass
it on each call. Passing credentials to an adapter constructor raises
`TypeError`, because constructors have no `**kwargs`.

| Auth | Use it when | Owner (whose context) | `owner_id=` on the same call |
|---|---|---|---|
| `UserContextAuth` | A Salesforce user signs in to your app | `auth.user_id` | Must equal `auth.user_id`, otherwise `ValueError` |
| `ContextAuth(*, private_key, consumer_key, subject, login_url, aid, xid, token_ttl=3600)` (keyword-only) | Your backend acts for a customer | `xid` | Ignored |
| `ApiKeyAuth(api_key, *, aid, xid, secret_server_url=None, token_ttl=3600)` | A platform gives you an API key instead of a private key | `xid` | Ignored |

- `owner_type` defaults to `"employee"` for `UserContextAuth` and
  `"individual"` for the other two. Override it with the adapter's
  `owner_type=` argument.
- `aid` is the registered agent id. It must match the adapter's `agent_id`.
- `xid` is your id for the end customer, for example `"cust-42"`. Take it from
  your app's authenticated session, never from chat text.
- `login_url` is a bare host such as `acme.my.salesforce.com`, with no scheme
  or path.
- `auth.get_token()` / `await auth.aget_token()` return
  `(bearer_token, base_url)`. Adapters call these for you. The token is
  refreshed 5 minutes before it expires, and once more if Beacon answers
  `401`.

Building auth objects, the sign-in flow for `UserContextAuth`, and the
Connected App setup are covered in [AUTH.md](AUTH.md).

### 2.2 Where `auth=` goes

| Adapter | Methods that take `auth=` |
|---|---|
| Claude | `apply_to`, `hooks`, `mcp_server`, `default_tools`, `make_context_retrieval_tool`, `make_get_context_pack_tool`, `start_session`, `push`, `ingest`, `get_context`, `get_session`, `list_sessions`, `get_context_pack_instruction` |
| LangGraph | `run`, `stream`, `ingest`, `get_context_pack_list`, `get_context_pack_instruction`. The tools from `default_tools()` use the auth of the turn they run in. |
| Google ADK | `bind_auth(session_id, auth)` before the session's first turn. `get_context`, `add_participant` and `get_context_pack_instruction` also take `auth=`. |
| OpenAI | `instructions_provider`, `default_tools`, `make_context_retrieval_tool`, `make_get_context_pack_tool`, `run_hooks`, `start_session`, `push`, `ingest`, `get_context`, `get_session`, `list_sessions`, `get_context_pack_instruction` |
| Foundry | `run`, `stream`, `default_tools`, `make_get_context_tool`, `make_get_context_pack_tool`, `get_context`, `recall_customer_context`, `get_context_pack`, `get_context_pack_list`, `get_context_pack_instruction`, `start_session`, `snapshot`. Use `bind_auth(session_id, auth)` before a direct `agent.run()`. |

A tool or hook built with an auth keeps using that auth.

### 2.3 `ApiKeyAuth`

```python
import os
from agentic_context import ApiKeyAuth

auth = ApiKeyAuth(
    os.environ["MY_PLATFORM_API_KEY"],
    aid="support-bot",
    xid="cust-42",
    secret_server_url="https://secrets.example.com",   # or set AGENTIC_CONTEXT_SECRET_SERVER_URL
)
```

- Nothing happens at construction. On the first call that needs a token, the
  SDK sends `GET {secret_server_url}/api/secret` with the key in an
  `x-api-key` header, and reads back a Connected App bundle (`privateKey`,
  `consumerKey`, `subject`, `loginUrl`, and an optional `agentId`).
- From then on it behaves exactly like `ContextAuth` with the same `aid` and
  `xid`. Instances with the same `api_key` and secret server share the fetched
  bundle for 15 minutes.
- **There is no default secret server.** If you pass neither
  `secret_server_url=` nor `AGENTIC_CONTEXT_SECRET_SERVER_URL`, the first call
  raises `ValueError`. The environment variable is read when the auth is
  constructed, so set it before then. The URL must be `https://`.
- The bundle's login host must be a `*.salesforce.com` host, and its
  required fields must be present, otherwise `ValueError`. The response body
  is never included in the error.
- One API key maps to one agent. A multi-agent app holds one key per agent
  ([§5.8](#58-multi-agent-handoff-one-key-per-agent)). After the first token
  fetch the bundle's agent id is available as `auth.agent_id` (empty if the
  bundle has none). Adapters don't read it: always pass `agent_id=` and `aid=`.
- An empty `api_key`, `aid` or `xid` raises `ValueError` at construction.

### 2.4 Lifecycle rules (all adapters)

| Rule | Detail |
|---|---|
| One adapter per agent, per process | Build it at startup. It serves every user. |
| One auth object per user | Connections are keyed by the auth object. A new auth per request runs a new token exchange each time. |
| One session has one owner | The first call on a `session_id` binds it to that owner. A call with another owner raises `ValueError` (`belongs to another owner`). The same user with a new auth object is fine. |
| `end_session(session_id)` | Frees the id and its per-session state. It doesn't release the auth. |
| `release(auth)` | Final. It flushes and closes that user's connection. Later calls with that auth, and building tools or hooks with it, raise `RuntimeError`. Tools and hooks built earlier stop working: tools answer `not_ready`, and hooks skip their Beacon calls and log it. |
| `close()` | At shutdown. It drains pending deliveries (up to 30 s per session) and releases everyone. Calls after `close()` raise `RuntimeError("<Adapter> is closed")`. |

Sessions are never explicitly closed in Beacon. Reusing a `session_id` later
continues the same conversation, and a new `session_id` for the same owner
still recalls earlier conversations.

**Session fallback.** When you omit `session_id`, `get_context` on Claude and
OpenAI (and ADK outside a turn) falls back to the session this adapter
instance most recently wrote for that owner, and returns `None` if there is
none. This is tracked in memory only: after a restart, or for sessions written
by another process, pass the `session_id`. LangGraph and Foundry always need
a `session_id`.

### 2.5 Environment variables

The SDK reads only these. Explicit arguments always win, and an empty string
counts as unset. The two ADK variables are read on each conversation open; an
empty or non-numeric value makes the adapter log `_inject_fast_context failed`
and skip context seeding for that conversation.

| Variable | Read by | Effect |
|---|---|---|
| `CDP_DATASPACE` | Claude, LangGraph, ADK, OpenAI | Fallback for `dataspace=`, then `"default"`. Foundry doesn't read it. |
| `AGENTIC_CONTEXT_SECRET_SERVER_URL` | `ApiKeyAuth` | Fallback for `secret_server_url=`. Must be `https://`. |
| `FAST_CONTEXT_OPEN_RETRIES` (default `0`) | ADK | How many times to re-read context at conversation open when the first read is empty |
| `FAST_CONTEXT_OPEN_BACKOFF_S` (default `1.2`) | ADK | Seconds between those re-reads |

The `SF_PRIVATE_KEY_FILE`, `SF_CONSUMER_KEY`, `SF_INTEGRATION_USER` and
`SF_LOGIN_HOST` variables used in the guides are your app's settings. The SDK
doesn't read them.

### 2.6 Context packs (all adapters)

A **context pack** is a named bundle of structured customer data (for example
plan rules or open claims) that your Salesforce admin publishes for an agent.
Every adapter gives the model a `get_context_pack` tool and shows it the
catalog of available packs.

- **Catalog.** Fetched from `GET /api/v1/agentic/runtime-context-packs` when a
  session opens. It is per agent: one cache shared by every user of the
  adapter. It is rendered as a line `[Available context packs]` followed by a
  JSON object keyed by pack id:

  ```json
  {
    "PlanRules": {
      "description": "Plan coverage rules for the customer",
      "dataNeeds": [
        {"name": "plan", "dataNeedDescription": "Current plan", "parameters": ["region"]}
      ],
      "version": 3
    }
  }
  ```

  A failed fetch logs a warning and keeps the previous catalog (initially
  empty).
- **Mid-session refresh.** Pass `context_pack_catalog_ttl_s=` to the
  constructor to refetch the catalog on any turn once the cached copy is that
  many seconds old. `None` (default) is off, `0` refetches every turn, and a
  negative or non-numeric value raises `ValueError`. When a pack's `version`
  goes up, its entry carries a `notice` until the next refresh.
- **Instruction.** The guidance that teaches the model to use the catalog is
  fetched from `GET /api/v1/agentic/prompts/system/context_pack_instruction`
  and pinned per session. If that fails, the bundled
  `CONTEXT_PACK_INSTRUCTION` is used, and new sessions keep using the bundled
  text for about 10 seconds before retrying. It is attached only when the
  catalog has at least one pack.
- **Versions.** If the model omits `context_pack_version`, or sends one older
  than the catalog's, the adapter sends the catalog's version.
- **Params.** The owner is bound server-side: an `owner_id` key in `params` is
  removed. Blank values are dropped. With `param_defaults=` (where supported),
  your fixed values are merged into every call. A key the model sends
  overrides the default, and a blank model value drops the key.
- **`valid_pack_ids`** (where supported) is a fallback used until the first
  non-empty catalog arrives. Foundry differs: a `valid_pack_ids` you pass
  replaces the catalog ([§7.6](#76-context-packs)). OpenAI follows this
  fallback and also locks the list to one value per adapter
  ([§6.3](#63-tools)).
- **Timeout.** `CONTEXT_PACK_TIMEOUT_S` is `60.0` seconds per call.

The tool never raises. It returns JSON with one of these `status` values.
Every status other than `ok` also carries `context_pack_id` and a readable
`message`.

| `status` | Meaning | Extra fields |
|---|---|---|
| `ok` | The pack was read | `context_pack_id`, `context`, and `context_pack_version` when pinned |
| `invalid_pack` | The id isn't in the catalog (or the catalog isn't loaded yet) | `valid_pack_ids` (sorted) |
| `pack_removed` | The pack was listed earlier and is gone (dropped from the catalog, or Beacon answered `404`/`410`) | `valid_pack_ids` |
| `invalid_version` | `context_pack_version` wasn't an integer | none beyond those two |
| `version_expired` | The pack was republished. The adapter updates its catalog so one retry succeeds. | `requested_version`, `latest_version`, `latest` |
| `not_ready` | The read failed (timeout, endpoint unavailable, no owner) | `detail`, for example `request failed: ReadTimeout` |

### 2.7 HTTP observer (Claude and ADK)

`http_observer=` takes a callable (sync or async) that receives one event per
Beacon request and one per response:

```python
def on_beacon_call(event: dict) -> None:
    print(event["phase"], event["method"], event["url"], event.get("status"))

adapter = ClaudeAdapter(agent_id="support-bot", http_observer=on_beacon_call)
```

| `phase` | Keys |
|---|---|
| `"request"` | `phase`, `callId`, `ownerId`, `method`, `url`, `requestBody`, `timestamp` |
| `"response"` | `phase`, `callId`, `ownerId`, `method`, `url`, `status`, `latencyMs`, `responseBody`, `timestamp`. ADK also adds `traceId`: a dict of the server's correlation headers (for example `{"x-request-id": "8f3c2a"}`), or `None`. |

- `callId` pairs a request with its response. A transport failure produces a
  request with no response.
- `ownerId` is the owner the call ran for (`xid` or `user_id`). `url` is the
  full URL without its query string. Headers, including the bearer
  token, are never sent to the observer.
- Bodies are decoded (JSON is pretty-printed), `None` when empty, and capped at
  20,000 characters with a `(truncated)` suffix.
- The token exchange doesn't pass through the observer.
- Exceptions in the observer are swallowed.
- Claude honors it only with `use_async=True` and logs a warning otherwise.


### 2.8 Limits and delivery

Ingestion goes through the Data Cloud
[Streaming Ingest API](https://developer.salesforce.com/docs/data/data-cloud-int/references/data-cloud-ingestionapi-ref/c360-a-api-get-started.html#streaming-ingest-api-limits).
The SDK handles its limits for you:

| Limit or failure | How the SDK handles it |
|---|---|
| 200 KB per request | Large batches are split into sequential requests of up to 180 KB each, in order. If one fails after retries, the remaining ones aren't sent. A typical turn (1 to 2 KB) is one request. |
| 250 requests per second per org (HTTP `429`) | Retried |
| HTTP `408`, `500`, `502`, `503`, `504` | Retried |
| Connection failures and timeouts (10 s per request) | Retried. A connection dropped in the middle of a response may not be. |
| HTTP `401` | The token is refreshed and the request is retried once ([§8](#http-401)) |
| HTTP `409` when creating a conversation or session | Treated as success: the conversation already exists |
| Other statuses (`400`, `403`, `404`, `413`, `422`) | Not retried |

Retries: up to 3 retries (4 attempts), waiting a random time between 0 and
1 s, 2 s, then 4 s (capped at 30 s). The policy is fixed and can't be
configured.

**What you need to handle:**

- **Ingested data takes about 30 seconds to become readable.** Context from a
  turn isn't available to `get_context()` or the recall tool immediately.
- **Sustained throttling means the org is over capacity.** A conversation makes
  1 to 3 requests per turn, so this only matters with hundreds of concurrent
  conversations. Spread out conversation starts and watch for retries.
- **Delivery runs in the background** (async mode). A batch that still fails after retries
  is dropped and logged at `ERROR` ([§8](#records-not-appearing)). Snapshot
  flows can re-run; re-running writes duplicates, because nothing is
  de-duplicated.

On `LangGraphAdapter` you can observe each batch with `ingestion_callbacks=`.
Write a class with the three methods. They must not raise or block:

```python
import logging

from agentic_context import LangGraphAdapter, Record

log = logging.getLogger("myapp.ingest")


class IngestMonitor:
    def on_success(self, records: list[Record], status_code: int) -> None:
        log.info("delivered %d records (HTTP %d)", len(records), status_code)

    def on_retry(self, records: list[Record], error: Exception, attempt: int, delay: float) -> None:
        log.warning("retry %d in %.1fs: %s", attempt, delay, error)

    def on_error(self, records: list[Record], error: Exception, attempts: int) -> None:
        log.error("dropped %d records after %d attempts: %s", len(records), attempts, error)


adapter = LangGraphAdapter(
    graph=build_graph,                  # the builder from §4.2
    agent_id="support-bot",
    ingestion_callbacks=IngestMonitor(),
)
```

The other adapters report delivery failures in their logs.

---

## 3. Claude Agent SDK adapter

`ClaudeAdapter` adds customer context and context packs to a Claude Agent SDK agent
through an in-process MCP server and three hooks. Guide:
[adapters/claude-agent-sdk.md](adapters/claude-agent-sdk.md).

### 3.1 Constructor

```python
ClaudeAdapter(
    agent_id: str,
    *,
    dataspace: str | None = None,
    owner_type: str | None = None,
    use_async: bool = True,
    http_observer: Callable[[dict], Any] | None = None,
    context_mode: str = "auto",
    agent_participant_variable: dict | None = None,
    context_pack_catalog_ttl_s: float | None = None,
)
```

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered agent id |
| `dataspace` | `CDP_DATASPACE`, then `"default"` | Data Cloud dataspace |
| `owner_type` | from the auth ([§2.1](#21-auth-types-at-a-glance)) | Override the owner type |
| `use_async` | `True` | Leave on for agents. See [§3.7](#37-sync-mode). |
| `http_observer` | `None` | See [§2.7](#27-http-observer-claude-and-adk) |
| `context_mode` | `"auto"` | `"auto"` seeds context on the first turn of a session. `"manual"` never seeds; the model calls the recall tool. |
| `agent_participant_variable` | `{"AiAgentType": "ClaudeAgentSDK", "AiAgentApiName": <agent_id>, "AiAgentVersionApiName": "v1", "AiAgentTemplateApiName": "default"}` | Replaces the agent participant block sent to Beacon |
| `context_pack_catalog_ttl_s` | `None` | See [§2.6](#26-context-packs-all-adapters) |

Properties: `agent_id`, `context_mode`, and
`capabilities = Capabilities(working=True, persistent=False)`.

### 3.2 Methods

Every per-conversation method is a coroutine (`await` it) in both async and
sync mode. The wiring helpers are plain functions.

**Wiring (sync)**

| Signature | Returns |
|---|---|
| `apply_to(options, session_id=None, owner_id=None, *, server_name="context", add_system_prompt_guidance=True, auth=None)` | A new `ClaudeAgentOptions` with the MCP server, both tool names in `allowed_tools`, and the hooks merged in. See [§3.5](#35-apply_to). |
| `hooks(session_id, owner_id=None, *, context_formatter=None, existing_hooks=None, inject_context_pack_instruction=True, system_prompt=None, auth=None)` | A hooks dict. See [§3.4](#34-hooks). |
| `mcp_server(session_id=None, owner_id=None, *, name="context", auth=None)` | An SDK MCP server (version `"1.0.0"`) with both tools. It doesn't touch `allowed_tools`. |
| `default_tools(session_id=None, owner_id=None, *, auth=None)` | `[recall_customer_context, get_context_pack]` |
| `make_context_retrieval_tool(session_id=None, owner_id=None, *, auth=None)` | The recall tool alone |
| `make_get_context_pack_tool(session_id=None, owner_id=None, *, param_defaults=None, timeout=CONTEXT_PACK_TIMEOUT_S, auth=None)` | The pack tool alone |
| `context_system_prompt_guidance(*, tool_name="recall_customer_context")` | A short system-prompt paragraph telling the model when to call the recall tool |
| `set_context_mode(mode)` | Changes the mode. Input is normalized (whitespace stripped, lower-cased, `_` and spaces become `-`), the same as the `context_mode` kwarg. Any other value than `"auto"` or `"manual"` raises `ValueError`. |

**Per conversation (async)**

| Signature | Returns / behavior |
|---|---|
| `start_session(session_id, *, owner_id=None, title="", auth=None)` | `{"sessionId": session_id, "ownerId": owner, "agentId": agent_id}`. Optional: the first ingest creates the session anyway. |
| `push(session_id, input_data, *, owner_id=None, auth=None)` | Ingests new turns from a Claude transcript. `input_data` is a Stop-hook style dict with `transcript_path` and `session_id` (Claude's own conversation id), plus optional `last_assistant_message`. A no-op if `transcript_path` or `session_id` is missing. |
| `ingest(session_id, records, *, owner_id=None, auth=None)` | Ingests `Record`s you built yourself |
| `get_context(session_id=None, *, owner_id=None, auth=None)` | The context payload (`{"userContext": [{"sourceType": "Profile", "entry": "Prefers email"}]}`) or `None` if the read fails. Missing or mismatched auth still raises. |
| `get_session(session_id=None, *, owner_id=None, auth=None)` | The session's entries, or `None` |
| `list_sessions(owner_id=None, *, auth=None)` | The owner's sessions, or `[]` if the read fails. Missing or mismatched auth still raises. |
| `get_context_pack_instruction(session_id, *, auth=None)` | The instruction text pinned for the session. A failed fetch falls back to the bundled instruction, and without `auth` the bundled text is returned unpinned. Raises `RuntimeError` for a released auth or closed adapter, and `ValueError` if the session belongs to another owner. |
| `end_session(session_id)` / `end_session_sync(session_id)` | [§2.4](#24-lifecycle-rules-all-adapters) |
| `release(auth)` / `release_sync(auth)` | [§2.4](#24-lifecycle-rules-all-adapters) |
| `close()` | [§2.4](#24-lifecycle-rules-all-adapters) |

### 3.3 Tools

| Tool | Wire name (server `"context"`) | Inputs |
|---|---|---|
| `recall_customer_context` | `mcp__context__recall_customer_context` | `topic` (string). The SDK's schema marks it required, but the tool accepts a call without it. A hint for the model only; it isn't sent to Beacon. |
| `get_context_pack` | `mcp__context__get_context_pack` | `context_pack_id` (string, required), `params` (a JSON object encoded as a string, for example `"{\"region\": \"EMEA\"}"`), `context_pack_version` (integer, optional) |

To use `param_defaults` or a custom `timeout`, build your own server with your
own pack tool **instead of** the default one. Don't register two tools named
`get_context_pack`:

```python
from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server

PROMPT = "You are a helpful support agent."
server = create_sdk_mcp_server(
    name="context",
    version="1.0.0",
    tools=[
        adapter.make_context_retrieval_tool("conv-1", auth=auth),
        adapter.make_get_context_pack_tool("conv-1", auth=auth, param_defaults={"region": "EMEA"}),
    ],
)
options = ClaudeAgentOptions(
    system_prompt=PROMPT,
    mcp_servers={"context": server},
    allowed_tools=["mcp__context__recall_customer_context", "mcp__context__get_context_pack"],
    hooks=adapter.hooks("conv-1", auth=auth, system_prompt=PROMPT),
)
```

### 3.4 `hooks()`

Returns a dict with three keys, `"UserPromptSubmit"`, `"Stop"` and
`"PreCompact"`. Each holds a list with one `HookMatcher(matcher=".*")`.

| Hook | What it does |
|---|---|
| `UserPromptSubmit` | Attaches seeded context (auto mode, first turn), the pack instruction and the catalog as `additionalContext` |
| `Stop` | Reads the new part of the transcript and ingests the turn in the background |
| `PreCompact` | Forgets what was attached, so the next turn attaches it again after compaction |

| Parameter | Purpose |
|---|---|
| `session_id` | Your Beacon session id |
| `owner_id` | Optional. Must equal `auth.user_id` with a `UserContextAuth`; ignored otherwise. |
| `context_formatter` | `(payload: dict) -> str` for the seeded context. Return `""` to suppress it. |
| `existing_hooks` | Your own hooks dict. Yours run first in shared events, and your dict isn't modified. |
| `inject_context_pack_instruction` | `False` leaves the instruction out. Use it with `get_context_pack_instruction()` if you place the text in your own prompt. |
| `system_prompt` | Your `ClaudeAgentOptions.system_prompt`. If it already contains the instruction, the hook doesn't attach it again. |
| `auth` | Required |

The `UserPromptSubmit` hook returns:

```python
{
    "hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": (
            "[Context from prior conversations]\n- [Profile] Prefers email\n\n"
            "<context-pack instruction text>\n\n"
            "[Available context packs]\n{\"PlanRules\": {\"description\": \"Plan coverage rules\", \"dataNeeds\": []}}"
        ),
    }
}
```

or `{}` when there is nothing new to attach. The default formatter writes
`[Context from prior conversations]` and one `- [<sourceType>] <entry>` line
per context entry.

The instruction is attached only when the catalog lists at least one pack.
The catalog block is attached on a conversation's first turn even when it is
empty (`{}`). Both are attached once per Claude conversation, and again after
a compaction, when their text changes, or when the turn that carried them
never reached `Stop`.

Composing with your own hooks:

```python
from claude_agent_sdk import HookMatcher

my_hooks = {
    "PreToolUse": [HookMatcher(matcher="Bash", hooks=[block_dangerous_commands])],
    "Stop": [HookMatcher(matcher=".*", hooks=[log_turn])],
}
options = ClaudeAgentOptions(hooks=adapter.hooks("conv-1", auth=auth, existing_hooks=my_hooks))
# Stop now runs log_turn, then the adapter's ingest hook.
```

Don't merge with `{**my_hooks, **adapter.hooks("conv-1", auth=auth)}`: that overwrites one
`Stop` with the other.

`hooks()` makes no network call. Beacon is first contacted on the first turn.
All hook work is best-effort: a failed read or ingest logs a warning and the
turn proceeds.

### 3.5 `apply_to()`

```python
options = adapter.apply_to(ClaudeAgentOptions(system_prompt=PROMPT), session_id="conv-1", auth=auth)
```

- Returns a new options object (`dataclasses.replace`), so the original is
  unchanged.
- Adds the MCP server under `server_name`, adds both tool wire names to
  `allowed_tools`, and merges `hooks()` with any hooks already on the options.
- `add_system_prompt_guidance` controls whether the pack instruction is
  injected (the name is kept for compatibility).
- Calling it twice with the same arguments gives the same result.
- Raises `ValueError` if `server_name` is already used by a server this call
  would overwrite (re-applying to options this adapter already wired is fine),
  and `TypeError` if `options` isn't a dataclass or `options.mcp_servers` is a
  file path rather than a dict.
- A context server this adapter added earlier under a different `server_name`
  is removed, along with its tool names in `allowed_tools`.

### 3.6 Context modes

| Mode | Behavior |
|---|---|
| `"auto"` (default) | Context is seeded into the first turn of each session. The recall tool is available for later lookups. |
| `"manual"` | Nothing is seeded. The model calls `recall_customer_context` when it needs context. |

The catalog and pack tool work the same in both modes.

### 3.7 Sync mode

`use_async=False` makes ingestion block until the POST returns. Caveats:

- Methods are still coroutines: `await adapter.close()`, not
  `adapter.close()`.
- `hooks()` returns plain `def` callbacks, which the Claude Agent SDK's
  `query()` can't use. Use sync mode only for direct calls such as `ingest`
  and `get_context`.
- The pack tool returns `not_ready`.
- `http_observer` is ignored with a warning.

### 3.8 Gotchas

- Build the options per conversation (`apply_to(options, session_id=sid,
  auth=auth)`). The adapter itself is shared.
- With `existing_hooks`, matchers this adapter added earlier are replaced,
  not duplicated.
- Pass your `system_prompt` to `hooks()` when wiring by hand, so the
  instruction isn't attached twice.

---

## 4. LangGraph adapter

`LangGraphAdapter` drives your compiled graph for one turn, injects context and
the pack catalog as `SystemMessage`s, and ingests the turn. Guide:
[adapters/langgraph.md](adapters/langgraph.md).

### 4.1 Constructor

```python
LangGraphAdapter(
    agent_id: str | None = None,
    *,
    graph: Any = None,
    reasoning_classifier: Callable | None = None,
    dataspace: str | None = None,
    owner_type: str | None = None,
    context_mode: str = "auto",
    context_header: str = "Previous context about this customer",
    context_message_id: str = "agentic-memory-context",
    context_dedupe: bool = False,
    context_rank_urgent: bool = False,
    on_session_start: Callable | None = None,
    on_session_end: Callable | None = None,
    on_turn_start: Callable | None = None,
    on_tool_start: Callable | None = None,
    on_tool_end: Callable | None = None,
    on_error: Callable | None = None,
    ingestion_callbacks: IngestionCallbacks | None = None,
    agent_participant_variable: dict | None = None,
    context_pack_catalog_ttl_s: float | None = None,
)
```

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Missing: `ValueError` with `agent_id is required; pass agent_id= to LangGraphAdapter`. If `graph` is missing too, the `graph` error is raised first. |
| `graph` | required | A compiled graph, or a builder ([§4.2](#42-graph-as-a-builder)). Missing: `ValueError("LangGraphAdapter requires graph=")` |
| `context_mode` | `"auto"` | `"auto"`, `"per-turn"` or `"manual"` ([§4.10](#410-context-policies)) |
| `dataspace` | `CDP_DATASPACE`, then `"default"` | Data Cloud dataspace |
| `owner_type` | from the auth | Override |
| `reasoning_classifier` | `None` | `(AIMessage) -> "reasoning" \| "reply"` for text next to tool calls ([§4.5](#45-snapshot-record-mapping)) |
| `context_header` | `"Previous context about this customer"` | First line of the injected context block |
| `context_message_id` | `"agentic-memory-context"` | Id of the injected context `SystemMessage` |
| `context_dedupe` | `False` | Drop duplicate context entries |
| `context_rank_urgent` | `False` | Put urgent entry types (`open_case`, `sla_breach`, `churn_risk`, `escalation`) first |
| `on_*` hooks | `None` | [§4.7](#47-hooks-and-events) |
| `ingestion_callbacks` | `None` | `IngestionCallbacks` with `on_success`, `on_retry`, `on_error` per batch |
| `agent_participant_variable` | `AiAgentType="LangGraph"` | Replaces the agent participant block |
| `context_pack_catalog_ttl_s` | `None` | See [§2.6](#26-context-packs-all-adapters) |

Use the adapter as an async context manager (`async with adapter:`), or call
`await adapter.close()` at shutdown. `run()`, `stream()` and `ingest()` outside
an open adapter raise `RuntimeError` ("LangGraphAdapter must be used as
`async with adapter:`"). After `close()` they raise
`RuntimeError("LangGraphAdapter is closed")`, and entering the adapter again
raises `RuntimeError("LangGraphAdapter is closed; build a new one")`.

Read-only properties: `context_mode`, `context_policy` (the resolved policy
object).

### 4.2 `graph=` as a builder

Pass a plain function `(sdk_tools) -> compiled graph` so you can bind the SDK
tools into your model:

```python
def build_graph(sdk_tools):
    return create_react_agent(llm, [*sdk_tools, order_status], checkpointer=MemorySaver())

adapter = LangGraphAdapter(graph=build_graph, agent_id="support-bot")
```

- A value is treated as a builder when it is callable and has neither
  `astream_events` nor `get_state`.
- An `async def` builder raises `TypeError`. The message starts with
  "graph= builder must be a plain (sync) function; it returned a coroutine"
  and tells you to remove `async` from the builder.
- A builder that returns something other than a compiled graph raises
  `TypeError("graph= builder must return a compiled graph (call .compile() on
  your StateGraph); got <type>")`.

### 4.3 Methods

| Signature | Returns / behavior |
|---|---|
| `run(inputs, *, session_id, owner_id=None, auth=None)` | Runs one turn and returns its `list[Record]`. `inputs` is a string (the user message) or a graph input dict. |
| `stream(inputs, session_id, *, owner_id=None, auth=None)` | Async generator of `Record`s as the turn runs. One POST per turn, at the end. |
| `ingest(records, *, owner_id=None, auth=None)` | Ingests records you built or got from `snapshot()` |
| `snapshot(session_id)` | Sync. Reads the graph's checkpointed state for `thread_id = session_id` and returns its records. Makes no network call. |
| `default_tools()` | `[recall_customer_context, get_context_pack]` |
| `make_context_retrieval_tool()` | The recall tool alone |
| `make_get_context_pack_tool(valid_pack_ids, *, param_defaults=None, timeout=CONTEXT_PACK_TIMEOUT_S)` | The pack tool alone |
| `get_context_pack_list(*, auth=None)` | The raw catalog payload, or `None` |
| `get_context_pack_instruction(session_id, *, auth=None)` | The instruction pinned for the session |
| `end_session(session_id)`, `release(auth)`, `close()` | [§2.4](#24-lifecycle-rules-all-adapters) |

`stream()` notes:

- The thread id is `session_id`, so the graph's checkpointer keeps state per
  session.
- Records it yields are already being ingested. Don't pass them to
  `ingest()`.
- If you break out of the loop early, wrap it in
  `contextlib.aclosing(adapter.stream(inputs, sid, auth=auth))` so the partial
  turn is ingested right away. Otherwise it is ingested later, at
  `end_session()` or `close()`.
- Each turn's records share `interaction_id = "turn-<session_id>-<12 hex chars>"`,
  for example `turn-ses-1-ec4e47c4c22b`.
- To attach your own LangChain callbacks, use `graph.with_config(callbacks=[my_handler])`
  before passing the graph in.

Snapshot flow:

```python
await graph.ainvoke({"messages": [("human", "Where is order A-1001?")]},
                    config={"configurable": {"thread_id": "ses-1"}})
records = adapter.snapshot("ses-1")
await adapter.ingest(records, auth=auth)        # one add_entries call; re-running writes duplicates
```

To snapshot in a different process from the one that ran the graph, compile
the graph with the same durable checkpointer (Postgres or SQLite) in both.

### 4.4 Messages injected into the graph input

Before each turn, `run()` and `stream()` prepend these `SystemMessage`s, in
this order. Stable ids let the `add_messages` reducer replace them instead of
piling up copies.

| Message id | When | Content |
|---|---|---|
| `agentic-memory-recall-tool-instruction` | `"auto"` and `"per-turn"` modes | When to call `recall_customer_context` |
| `agentic-context-pack-list` | Every turn, every mode | Pack instruction (if the catalog has packs) and the `[Available context packs]` block |
| `agentic-memory-context` (or your `context_message_id`) | When the policy fetches context | `context_header` followed by the context entries |

### 4.5 Snapshot record mapping

| Message | Records |
|---|---|
| `HumanMessage` | `user_message` |
| `AIMessage` with text and `tool_calls` | `agent_reasoning` (or `agent_response` if `reasoning_classifier` returns `"reply"`), plus one `tool_call` per call |
| `AIMessage` with `tool_calls` only | One `tool_call` per call |
| `AIMessage` with text only | `agent_response` |
| `ToolMessage` | `tool_result` |
| Any other message | `agent_reasoning` |

`tool_call` event ids are `step-tool-call-<session_id>-<message_index>-<call_index>-<tool_name>`.
Snapshot records share `interaction_id = "turn-<session_id>-snapshot"`.

If the graph was driven by `run()` or `stream()` with a checkpointer, the
`SystemMessage`s the adapter injected are stored in the graph state, and
`snapshot()` returns them as `agent_reasoning` records (the "Any other
message" row).

### 4.6 Tools

| Tool | Inputs | Behavior |
|---|---|---|
| `recall_customer_context` | None (takes no arguments) | In `"auto"` and `"per-turn"` modes it returns the context the adapter already fetched for the session (`{"userContext": []}` if that fetch failed or was empty). In `"manual"` mode nothing is pre-fetched, so each call fetches context (the result isn't cached). |
| `get_context_pack` | `context_pack_id`, `params` (dict), `query` (optional), `context_pack_version` (optional) | [§2.6](#26-context-packs-all-adapters) |

Both tools use the auth of the turn they run in. Tool records are produced
only for real LangChain tools (`@tool` or similar). A plain function called
inside a node produces none.

### 4.7 Hooks and events

All hooks are optional constructor kwargs. Exceptions in them are logged and
never raised.

| Hook | Signature | Fires |
|---|---|---|
| `on_session_start` | `(session_id: str) -> None` | Every `stream()` call, before the graph runs. Not de-duplicated per session. |
| `on_session_end` | `(session_id: str \| None) -> None` | From `end_session(session_id)`, and from `close()` with the last session id seen (or `None`) |
| `on_turn_start` | `(event: TurnEvent) -> None` | Each `stream()` call, after the `SystemMessage`s are prepended |
| `on_tool_start` | `(event: ToolEvent) -> None` | A LangChain tool starts |
| `on_tool_end` | `(event: ToolEvent) -> None` | That tool ends successfully |
| `on_error` | `(event: ErrorEvent) -> None` | The graph raises (`"stream"`), a tool raises (`"tool"`, not for `interrupt()`), or a turn's ingest fails (`"ingest"`) |

The event types are frozen dataclasses exported from `agentic_context_langgraph`:

```python
@dataclass(frozen=True)
class TurnEvent:
    session_id: str
    inputs: Any                  # the inputs after the SystemMessages were prepended
    turn_started_at: datetime

@dataclass(frozen=True)
class ToolEvent:
    session_id: str
    tool_name: str
    tool_call_id: str | None
    args: dict[str, Any] | None
    output: Any | None
    started_at: datetime
    ended_at: datetime | None    # None on the start event

@dataclass(frozen=True)
class ErrorEvent:
    session_id: str
    phase: Literal["stream", "tool", "ingest"]
    exception: BaseException
    occurred_at: datetime
```

### 4.8 Retrieval helpers

For graphs that fetch context in their own node (`context_mode="manual"`), import
these from `agentic_context_langgraph`.

**`make_context_node`**

```python
make_context_node(
    client: AsyncRetrievalClient,
    *,
    agent_id: str,
    owner_id_key: str = "customer_id",
    session_id_from_config: bool | None = None,     # treated as True
    session_id_key: str | None = None,              # treated as "thread_id"
    into: str = "messages",
    owner_type: str = "individual",
    header: str = "Previous context about this customer",
    message_id: str | None = "agentic-memory-context",
    dedupe: bool = False,
    rank_urgent: bool = False,
    urgent_types: tuple = ("open_case", "sla_breach", "churn_risk", "escalation"),
)
```

Returns an async node `(state, config) -> dict`. It reads the session id from
`config["configurable"]["thread_id"]` and the owner from
`state["customer_id"]`, fetches context every time it runs, and returns
`{"messages": [SystemMessage(id="agentic-memory-context")]}`. With
`into="my_field"` it returns the formatted block as a string in that state
field. It is best-effort: on any error, if the session or owner id is
missing, or if the context payload is empty, it returns `{}`. `conversation_id_from_config` and
`conversation_id_key` are deprecated aliases.

```python
from agentic_context import AsyncRetrievalClient
from agentic_context_langgraph import make_context_node
from langgraph.graph import START, StateGraph

token, base_url = await auth.aget_token()
client = AsyncRetrievalClient(base_url, token, dataspace="default", auth=auth)   # your dataspace; refreshes on 401; close it yourself

workflow = StateGraph(SupportState)                          # a state with "messages" and "customer_id"
workflow.add_node("recall_context", make_context_node(client, agent_id="support-bot"))
workflow.add_node("llm", call_model)
workflow.add_edge(START, "recall_context")
workflow.add_edge("recall_context", "llm")
graph = workflow.compile()
```

**Formatting helpers**

| Function | Returns |
|---|---|
| `format_context_block(payload, *, header, dedupe, rank_urgent, urgent_types)` | The context block as a string, `""` when empty |
| `context_to_system_message(payload, *, header, message_id, dedupe, rank_urgent, urgent_types)` | A `SystemMessage`, or `None` when empty |
| `conversation_to_messages(payload)` | A Beacon session payload as LangChain messages |

### 4.9 Delivery modes

| | `run()` / `stream()` | `snapshot()` + `ingest()` |
|---|---|---|
| POSTs | One per turn | One per session |
| Context injection | Yes | No (you run the graph) |
| Best for | Live agents | Batch jobs, replays |

### 4.10 Context policies

`context_mode` picks a policy that decides, before each turn, whether to fetch
context:

| `context_mode` | Policy (slug) | Context fetch | Recall-tool instruction injected |
|---|---|---|---|
| `"auto"` (default) | `SessionFirstPolicy` (`session_first`) | First turn of each session | Yes |
| `"per-turn"` | `EveryTurnPolicy` (`every_turn`) | Every turn | Yes |
| `"manual"` | `NoFetchPolicy` (`no_fetch`) | Never (the recall tool fetches on demand) | No |

`"auto"` relies on the checkpointer to keep the context `SystemMessage` in state
across turns. **Without a checkpointer, use `"per-turn"`.**

Two more policies have no constructor option. Call them from your own node:

| Policy (slug) | Fetches when |
|---|---|
| `TimeDecayPolicy(ttl_seconds=60.0)` (`time_decay`) | Nothing was fetched yet, or `ttl_seconds` have passed |
| `TopicShiftPolicy(embedder=None, threshold=0.7)` (`topic_shift`) | Nothing was fetched yet, or the cosine similarity between the latest user text and the cached summary drops below `threshold`. It never refetches without an `embedder`, when the cached payload has no `summary`, or when the embedder raises. |

```python
from datetime import datetime, timezone
from agentic_context_langgraph import TimeDecayPolicy

policy = TimeDecayPolicy(ttl_seconds=120)
if policy.should_fetch(
    session_id="ses-1",
    turn_idx=3,
    last_user_text="Where is order A-1001?",
    last_payload=None,
    last_fetched_at=datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc),
):
    payload = await client.get_context("ses-1", "cust-42", "support-bot")
```

- `resolve_policy(value)` turns a slug, a policy instance or `None` (meaning
  `SessionFirstPolicy`) into a policy. An unknown slug raises `ValueError`.
- A custom policy is any object with that keyword-only `should_fetch`
  method (the `ContextPolicy` protocol).
- There is no `context_policy=` constructor kwarg. Passing one raises
  `TypeError`.
- Policy state is shared across adapter instances in the process, per
  `(owner, agent_id, session_id, Data Cloud host)`, in an LRU of 1024
  entries. `end_session` drops the entry.
- A failed fetch is logged and the turn runs without context. In `"auto"` mode
  the failed fetch still counts as the session's one fetch, so it isn't
  retried in that session.

### 4.11 Gotchas

- Don't add a second pack tool next to `default_tools()`. Tool names must be
  unique.
- `valid_pack_ids` on `make_get_context_pack_tool` is only a fallback until
  the first non-empty catalog.
- With `stream()`, don't re-ingest the yielded records.

---

## 5. Google ADK adapter

`GoogleAdkAdapter` adds customer context and context packs to an ADK `LlmAgent` through
tools and model/tool callbacks. ADK callbacks only see the session, so you
bind each session to its user with `bind_auth`. Guide:
[adapters/google-adk.md](adapters/google-adk.md).

### 5.1 Constructor

```python
GoogleAdkAdapter(
    agent_id: str,
    *,
    dataspace: str | None = None,
    owner_type: str | None = None,
    context_mode: str = "auto",
    http_observer: Callable[[dict], Any] | None = None,
    agent_participant_variable: dict | None = None,
    context_pack_catalog_ttl_s: float | None = None,
)
```

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered agent id |
| `dataspace` | `CDP_DATASPACE`, then `"default"` | Data Cloud dataspace |
| `owner_type` | from the auth | Override |
| `context_mode` | `"auto"` | `"auto"` seeds context at conversation open. `"manual"` never seeds. `"per-turn"` raises `ValueError`. |
| `http_observer` | `None` | See [§2.7](#27-http-observer-claude-and-adk). Always active (ADK is async-only). |
| `agent_participant_variable` | `AiAgentType="GoogleADK"` | Replaces the agent participant block |
| `context_pack_catalog_ttl_s` | `None` | See [§2.6](#26-context-packs-all-adapters). `None` fetches only at conversation open. `0` refetches on every model call. |

Properties: `agent_id`, `context_mode`, `owner_id` (read-only: the current
turn's owner, `xid` for `ContextAuth` / `ApiKeyAuth` and `user_id` for
`UserContextAuth`; `None` outside a turn or for an unbound session), and `capabilities = Capabilities(working=True, persistent=True)`.

### 5.2 Methods

| Signature | Returns / behavior |
|---|---|
| `bind_auth(session_id, auth)` | Async. Binds the ADK session to the user. Call it before the session's first turn. Binding the same session to a different owner raises `ValueError` (use a new `session_id`). A new auth for the same owner re-routes the session and re-opens the conversation. A released auth raises `RuntimeError`. |
| `default_tools()` | `[recall_customer_context, get_context_pack]` |
| `make_context_retrieval_tool()` | The recall tool alone |
| `make_get_context_pack_tool(valid_pack_ids, *, param_defaults=None, timeout=60.0)` | The pack tool alone |
| `callback_kwargs(*, before_model=None, after_model=None, before_tool=None, after_tool=None)` | `{"before_model_callback", "after_model_callback", "before_tool_callback", "after_tool_callback"}` for `LlmAgent(**kwargs)`, chained with yours |
| `wrap_before_model(existing=None)`, `wrap_after_model(existing=None)`, `wrap_before_tool(existing=None)`, `wrap_after_tool(existing=None)` | One callback each ([§5.4](#54-callbacks)) |
| `get_context(*, auth=None)` | Async. Inside a turn, context for the current session. Outside a turn, `auth=` is required (otherwise `ValueError`) and the read uses that owner's most recently written session. Returns `None` for an unbound session, an owner with no written session, or a read error. |
| `get_context_pack_instruction(session_id, *, auth=None)` | Async. The instruction pinned for the session. |
| `add_participant(participant_id, participant_type="agent", role="participant", *, auth=None)` | Async, best-effort. Registers another participant in the current conversation once it is open. Outside a turn, pass `auth=`. Failures are logged as warnings, not raised. |
| `hooks(*, on_conversation_start=None)` | [§5.6](#56-hooks-and-apply) |
| `apply(session_id, *, dataspace=None, system_prompt_override=None, **overrides)` | [§5.6](#56-hooks-and-apply) |
| `set_context_mode(mode)` | Changes the mode. `"per-turn"` raises `ValueError`. Switching to `"auto"` doesn't seed sessions that are already open. |
| `register_shutdown(timeout=10.0)` | Installs SIGINT and SIGTERM handlers that call `close()` and then re-raise the signal. Unreliable when the event loop runs on the main thread; prefer `try/finally` with `close()`. |
| `end_session(session_id)`, `release(auth)`, `close()` | Async. [§2.4](#24-lifecycle-rules-all-adapters) |

### 5.3 Tools

| Tool | Inputs | Returns |
|---|---|---|
| `recall_customer_context` | `topic` (hint only) | The context payload, or `{"userContext": []}` when empty |
| `get_context_pack` | `context_pack_id`, `params` (dict), `query` (optional), `context_pack_version` (optional) | [§2.6](#26-context-packs-all-adapters) |

Pinned pack ids or fixed params:

```python
tools = [
    adapter.make_context_retrieval_tool(),
    adapter.make_get_context_pack_tool(["PlanRules", "Claims"], param_defaults={"region": "EMEA"}),
]
```

### 5.4 Callbacks

`callback_kwargs()` is the usual way in. Pass your own callbacks as arguments
and the adapter chains them:

```python
agent = LlmAgent(
    name="support_agent",
    model="gemini-3-flash-preview",
    instruction="You are a helpful support agent.",
    tools=[*adapter.default_tools()],
    **adapter.callback_kwargs(before_model=log_request, after_tool=audit_tool),
)
```

| Callback | Adapter work | Your callback |
|---|---|---|
| `before_model` | Applies `system_prompt_override`, adds the pack instruction and catalog, and seeds context (auto mode, conversation open). Then runs yours, then records the user message. | Runs after the adapter's injections. Sync or async. Its return value is discarded. |
| `after_model` | Runs after yours. Buffers the model's reasoning, reply and tool calls. When the model gives a final answer (no tool call), ingests the whole turn. | Runs first. Must be sync. Its return value is returned. |
| `before_tool` | Runs after yours. Records the tool call (even if your callback returns a dict and ADK skips the tool). | Runs first. Must be sync. Its return value is returned. |
| `after_tool` | Runs after yours. Records the tool result. | Runs first. Must be sync. Its return value is returned. |

The `wrap_*` methods return the same callbacks one at a time, for agents that
assign callbacks individually.

### 5.5 Turn behavior and records

- Context is seeded once at conversation open (auto mode) under the heading
  `[Cross-session context from Data Cloud]`.
- Records are ingested at the end of each turn, when the model gives a final
  answer. The adapter then waits up to 20 s for delivery; anything slower
  finishes in the background.
- `tool_result` output is truncated to 2,000 characters.
- Event ids are `msg-<session_id>-<n>` for user messages and replies, and
  `step-<session_id>-<n>` for tool calls, tool results and reasoning.
- **A session that was never bound with `bind_auth` records and reads
  nothing. No error is raised; the dropped records are only logged as a
  warning.**

### 5.6 `hooks()` and `apply()`

For apps that build their agent from a config dict:

```python
def on_start(session_id: str, ctx: dict) -> dict | None:
    print("conversation opened:", session_id, "for", ctx["current_owner"])
    if session_id.startswith("billing-"):
        return {"system_prompt_override": "You are a billing specialist."}
    return None

# Both methods return the adapter, so they can be chained.
adapter.hooks(on_conversation_start=on_start)
adapter.apply("ses-1", context_mode="manual")
```

- `on_conversation_start(session_id, ctx)` is called once when a session's
  conversation opens (its first model call after `bind_auth`). `ctx` is a dict
  with `session_id`, `user_id` (ADK's `session.user_id`, informational only)
  and `current_owner` (the bound auth's owner). Return a dict of settings for
  that conversation, using the same keys as `apply()`, or `None` to keep the
  defaults. A hook that raises is logged and ignored.
- `apply()` sets settings for one conversation. Recognized keys:
  `system_prompt_override` (replaces the agent's instruction on every model
  call of that conversation; context and pack blocks are still added),
  `context_mode` (`"auto"` or `"manual"`, read when the conversation opens),
  and `dataspace` (stored but not used). An `owner_id` override is ignored:
  the owner always comes from `bind_auth`. Other keys have no effect.

### 5.7 Identity

Take the user's identity from your authenticated layer, not from
`session.user_id`. The ADK web UI always sends `user_id="user"`. Never let the
model extract identity from chat text.

### 5.8 Multi-agent handoff (one key per agent)

Several specialised agents can share one customer's context:

- One adapter, one `LlmAgent`, one `Runner` and one ADK session per agent.
- Each agent's auth uses its own `aid` and the **same** `xid`.
- Hand off in your app by sending the next user turn to a different Runner.

```python
billing = GoogleAdkAdapter(agent_id="billing-bot")
support = GoogleAdkAdapter(agent_id="support-bot")

billing_auth = ApiKeyAuth(os.environ["BILLING_API_KEY"], aid="billing-bot", xid="cust-42")
support_auth = ApiKeyAuth(os.environ["SUPPORT_API_KEY"], aid="support-bot", xid="cust-42")

await billing.bind_auth("ses-billing-1", billing_auth)
await support.bind_auth("ses-support-1", support_auth)
```

Each agent's turns stay in its own conversation, and whichever agent is active
sees the combined context. To register the receiving agent in the sending
conversation, call `await adapter.add_participant("support-bot")` from inside a
turn.

**Don't use ADK `sub_agents` / `transfer_to_agent` for this.** They keep every
agent in one ADK session, which becomes one conversation with mixed
authorship. Use separate session ids per agent: two sessions sharing an id
share one conversation.

### 5.9 Gotchas

- Always call `bind_auth` before a session's first turn.
- Put both `tools=[*adapter.default_tools()]` and
  `**adapter.callback_kwargs()` on the `LlmAgent`.

---

## 6. OpenAI Agents SDK adapter

`OpenAIAdapter` gives an OpenAI Agents SDK agent dynamic instructions, tools
and run hooks that ingest each turn in one POST. Requires
`openai-agents >= 0.3`. Guide:
[adapters/openai-agents.md](adapters/openai-agents.md).

### 6.1 Constructor

```python
OpenAIAdapter(
    agent_id: str,
    *,
    dataspace: str | None = None,
    owner_type: str | None = None,
    use_async: bool = True,
    context_mode: str = "auto",
    agent_participant_variable: dict | None = None,
    context_pack_catalog_ttl_s: float | None = None,
)
```

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered agent id |
| `dataspace` | `CDP_DATASPACE`, then `"default"` | Data Cloud dataspace |
| `owner_type` | from the auth | Override |
| `use_async` | `True` | Leave on ([§6.6](#66-sync-vs-async)) |
| `context_mode` | `"auto"` | `"auto"` seeds context once per conversation. `"manual"` never seeds. |
| `agent_participant_variable` | `AiAgentType="OpenAI"` | Replaces the agent participant block |
| `context_pack_catalog_ttl_s` | `None` | See [§2.6](#26-context-packs-all-adapters) |

There is no `http_observer`. `capabilities = Capabilities(working=True, persistent=False)`.

### 6.2 Methods

| Signature | Returns / behavior |
|---|---|
| `instructions_provider(base, session_id, owner_id=None, *, auth=None)` | An async callable for `Agent(instructions=)`. It returns `base`, the pack instruction (when the catalog has packs) and the catalog block, joined by blank lines. Context is seeded by `run_hooks`, not here. |
| `default_tools(session_id=None, owner_id=None, *, valid_pack_ids=None, auth=None)` | `[recall_customer_context, get_context_pack]` |
| `make_context_retrieval_tool(session_id=None, owner_id=None, *, auth=None)` | The recall tool alone |
| `make_get_context_pack_tool(valid_pack_ids, session_id=None, owner_id=None, *, auth=None, param_defaults=None, timeout=CONTEXT_PACK_TIMEOUT_S)` | The pack tool alone |
| `run_hooks(session_id, owner_id=None, *, user_input=None, next_hooks=None, auth=None)` | `RunHooks` that ingest the run ([§6.4](#64-run_hooks)) |
| `push(session_id=None, *, messages=None, items=None, owner_id=None, interaction_id=None, auth=None)` | Async. Ingests Chat Completions `messages` or Responses `items` (for example `result.to_input_list()`) without hooks. |
| `snapshot(session_id, *, messages=None, items=None, owner_id=None, interaction_id=None)` | Sync. Converts the same inputs to records without sending them. |
| `ingest(session_id, records, *, owner_id=None, auth=None)` | Async. Ingests `Record`s. |
| `start_session(session_id=None, *, owner_id=None, title="", auth=None)` | Async. Optional. |
| `get_context(session_id=None, *, owner_id=None, auth=None)` | Async. Context payload or `None`. |
| `get_session(session_id=None, *, owner_id=None, auth=None)` | Async. Session entries or `None`. |
| `list_sessions(owner_id=None, *, auth=None)` | Async. The owner's sessions, `[]` on error. |
| `get_context_pack_instruction(session_id, *, auth=None)` | Async. The instruction pinned for the session. |
| `set_context_mode(mode)` | Changes the mode |
| `end_session(session_id)`, `release(auth)`, `close()` | Async. [§2.4](#24-lifecycle-rules-all-adapters) |

### 6.3 Tools

| Tool | Inputs |
|---|---|
| `recall_customer_context` | `topic` (hint only) |
| `get_context_pack` | `context_pack_id`, `params` (JSON string), `context_pack_version` (optional) |

`valid_pack_ids` is **pinned once per adapter**. Calling
`make_get_context_pack_tool` (or `default_tools`) again with a different list
raises `RuntimeError` ("make_get_context_pack_tool was already called on this
adapter with pinned ids"). Calling `default_tools()` without `valid_pack_ids`
after a non-empty list was pinned also raises. Use the same list everywhere, or
a second adapter for a second list. Like other adapters, the list is a fallback until the first
non-empty catalog, not a filter.

### 6.4 `run_hooks()`

Build fresh hooks for every run and flush them in a `finally`:

```python
hooks = adapter.run_hooks(sid, user_input=text, auth=auth)
try:
    result = await Runner.run(agent, text, hooks=hooks)
finally:
    await hooks.flush()
```

| SDK event | What the hooks do |
|---|---|
| `on_agent_start` | Seeds context in auto mode |
| `on_llm_end` | Buffers model output |
| `on_tool_end` | Records a `tool_result` |
| `on_agent_end` | Flushes the turn |
| `on_handoff`, `on_tool_start` | Pass through to `next_hooks` |

- `user_input` is recorded as the turn's `user_message`. Don't also push it, or
  it is recorded twice.
- `hooks.interaction_id` is `turn-<session_id>-<12 hex chars>`, shared by
  every record in the run.
- `next_hooks=` chains your own `RunHooks`.
- With `Runner.run_streamed(agent, text, hooks=hooks)`, put the
  `async for event in result.stream_events()` loop inside the `try`.
- When resuming a run after a tool approval, use fresh hooks without
  `user_input`.

### 6.5 Record mapping

| Input entry | Record |
|---|---|
| `role="user"` | `user_message` |
| `role="assistant"` text | `agent_response` |
| `tool_calls` / `function_call` | `tool_call`, `variable={"Name": "order_status", "InputValueText": "{\"order_id\": \"A-1001\"}"}` |
| `role="tool"` / `function_call_output` | `tool_result`, `variable={"Name": "order_status", "OutputValueText": "Order A-1001 shipped yesterday."}` |
| `reasoning` | `agent_reasoning` |
| `role="system"` / `role="developer"` | Dropped |

A `tool_result` takes `Name` from the matching earlier tool call (empty if
none was seen), and its event id is `<call_id>-out`. Other event ids use the
entry's own id when it has one. Otherwise they are
`msg-<session_id>-<interaction_id or "snap">-<index>-<suffix>`.

### 6.6 Sync vs async

With `use_async=False`, ingestion blocks until the POST returns, and:

- `instructions_provider()` raises `RuntimeError("OpenAIAdapter.instructions_provider()
  requires use_async=True")`.
- `run_hooks()` raises `RuntimeError("OpenAIAdapter.run_hooks() requires use_async=True")`.
- The pack tool returns `not_ready`.

Use sync mode only for direct `push`, `ingest` and `get_context` calls.

### 6.7 Gotchas

- One `run_hooks()` per run gives one POST and one `interaction_id` per turn.
  Reusing hooks across runs merges turns.
- `on_agent_end` flushes a run that reaches its final output. A run that ends
  without one (an exception, a guardrail tripwire, an approval interruption or
  a cancelled stream) isn't posted until you call `flush()`. If you never call
  it, `close()` posts the turn and logs a warning. Always flush in a `finally`.

---

## 7. Microsoft Foundry adapter

`FoundryAdapter` plugs into a Microsoft Agent Framework `Agent` through its
context-provider and middleware extension points. Guide:
[adapters/microsoft-foundry.md](adapters/microsoft-foundry.md).

### 7.1 Constructor

```python
FoundryAdapter(
    agent_id: str,
    *,
    dataspace: str = "default",
    owner_type: str | None = None,
    agent_participant_variable: dict | None = None,
    context_pack_catalog_ttl_s: float | None = None,
)
```

| Kwarg | Default | Purpose |
|---|---|---|
| `agent_id` | required | Registered agent id |
| `dataspace` | `"default"` | Data Cloud dataspace. `CDP_DATASPACE` isn't read. |
| `owner_type` | from the auth | Override |
| `agent_participant_variable` | `AiAgentType="MicrosoftAgentFramework"` | Replaces the agent participant block |
| `context_pack_catalog_ttl_s` | `None` | See [§2.6](#26-context-packs-all-adapters) |

### 7.2 Methods

| Signature | Returns / behavior |
|---|---|
| `run(agent, messages, *, session, owner_id=None, auth=None)` | Async. Runs one turn with context and tools, ingests it, returns `list[Record]`. |
| `stream(agent, messages, *, session, owner_id=None, auth=None)` | Async generator of `Record`s. Text isn't token-streamed: tool records arrive as they happen, and assistant text arrives when the model call finishes. |
| `context_provider()` | A `FoundryContextProvider` (`source_id="agentic_context"`) for `Agent(context_providers=[])` |
| `bind_auth(session_id, auth)` | Async. Binds a session to a user for direct `agent.run()` calls. |
| `default_tools(session_id, owner_id=None, *, valid_pack_ids=None, auth=None)` | `[recall_customer_context, get_context_pack]` |
| `make_get_context_tool(session_id, owner_id=None, *, auth=None)` | The recall tool alone |
| `make_get_context_pack_tool(session_id, owner_id=None, *, valid_pack_ids=None, param_defaults=None, timeout=CONTEXT_PACK_TIMEOUT_S, auth=None)` | The pack tool alone ([§7.6](#76-context-packs)) |
| `get_context(session_id=None, *, owner_id=None, auth=None)` | Async. Context payload, or `None` (always `None` without a `session_id`). |
| `recall_customer_context(*, session_id=None, owner_id=None, topic="", auth=None)` | Async. What the recall tool returns. |
| `get_context_pack(context_pack_id, *, session_id, owner_id=None, params=None, param_defaults=None, timeout=CONTEXT_PACK_TIMEOUT_S, valid_pack_ids=None, context_pack_version=None, auth=None)` | Async. What the pack tool returns. |
| `get_context_pack_list(*, auth=None)` | Async. The raw catalog payload, or `None`. |
| `get_context_pack_instruction(session_id, *, auth=None)` | Async. The instruction pinned for the session. |
| `start_session(session_id, *, owner_id=None, title="", auth=None)` | Async. Optional. |
| `snapshot(session_id, *, session=None, owner_id=None, auth=None)` | Sync. Records from a stored `AgentSession`. Without `session=` and with none stored, raises `KeyError`. The message starts with "no AgentSession stored for 'ses-1'" and asks you to pass `session=` for a session restored from your own storage. |
| `end_session(session_id)`, `release(auth)`, `close()` | Async. [§2.4](#24-lifecycle-rules-all-adapters) |

Two turns at once on the same session raise `RuntimeError` ("a turn is
already running on session"). Run a session's turns one after another.

### 7.3 Wiring modes

Both modes produce the same records.

| Mode | How | Who ingests |
|---|---|---|
| Implicit (default) | `await adapter.run(agent, text, session=session, auth=auth)` with a plain `Agent` | `run()` / `stream()`, at the end of the turn |
| Attached provider | `Agent(client, instructions=PROMPT, context_providers=[adapter.context_provider()])`, then `adapter.run()` or a direct `agent.run()` after `bind_auth` | The provider's `after_run`, once per turn |

```python
agent = Agent(
    FoundryChatClient(credential=AzureCliCredential()),
    instructions="You are a helpful support agent.",
    context_providers=[adapter.context_provider()],
)
session = AgentSession(session_id="ses-1")
await adapter.bind_auth("ses-1", auth)
response = await agent.run("Where is order A-1001?", session=session)
```

If the agent already has this adapter's provider attached, `run()` doesn't add
a second one.

### 7.4 What is seeded and ingested

| Item | When |
|---|---|
| Customer context, as a `[Cross-session context]` block with one `- <entry>` line per entry | The first turn of each session |
| Pack catalog block | Every turn (fetched at session open, refreshed per `context_pack_catalog_ttl_s`) |
| Pack instruction | Every turn, when the catalog has packs and your instructions don't already contain it |

Each turn is ingested once and then flushed with a 20 s budget.

| Record | Source | `variable` |
|---|---|---|
| `user_message` | Input messages | none |
| `agent_response` | Assistant text | none |
| `agent_reasoning` | Reasoning content | `{"OutputValueText": "Checking the order system."}` |
| `tool_call` | Before a tool runs | `{"Name": "order_status", "InputValueText": "{\"order_id\": \"A-1001\"}"}` |
| `tool_result` | After a tool runs | `{"Name": "order_status", "OutputValueText": "Order A-1001 shipped yesterday."}` |

`tool_result` event ids are `<call_id>-result`. In implicit mode, if the model
call fails mid-turn, the records collected so far are ingested and the original
error is re-raised. With the provider attached to the agent, a failed turn is
not ingested.

### 7.5 Owner identity

| Entry point | Auth used |
|---|---|
| `run` / `stream` with `auth=` | That auth, and the session is bound to it |
| `run` / `stream` without `auth=`, or a direct `agent.run()` with the provider | The session's `bind_auth` binding. None: `ValueError`. |
| Other methods | Their `auth=` argument |
| Tools from `default_tools` / `make_*_tool` | The auth given to the factory |

Foundry has no session fallback: every call names its `session_id`.

### 7.6 Context packs

The automatic pack tool accepts the ids in the adapter's cached catalog as of
the start of the turn. If the catalog is empty or failed to load, every id is
rejected with `invalid_pack`.

**When you build the tool yourself, `valid_pack_ids` replaces the catalog.**
Other adapters treat it as a fallback; Foundry doesn't.

```python
pack_tool = adapter.make_get_context_pack_tool(
    "ses-1",
    valid_pack_ids=["PlanRules"],          # only this id is accepted
    param_defaults={"region": "EMEA"},
    timeout=30.0,
    auth=auth,
)
```

`run()`, `stream()` and the attached provider always add their own pack tool,
so a hand-built one only applies where you wire it yourself, such as a direct
`agent.run()` without the provider.

### 7.7 Gotchas

- `CDP_DATASPACE` isn't read. Pass `dataspace=` if yours isn't `"default"`.
- Call `bind_auth` before any direct `agent.run()`.

---

## 8. Troubleshooting

### Error messages

| Message contains | Cause | Fix |
|---|---|---|
| `auth= is required` | A call without `auth=`, or (Foundry) a turn on a session with no `bind_auth` | Pass the user's auth on the call, or bind the session first |
| `no auth is bound to it` (a warning, not an error) | ADK: a turn ran on a session with no `bind_auth`. Its records were dropped and no context was read. | Call `bind_auth` before the session's first turn |
| `got an unexpected keyword argument` on an adapter constructor | Credentials or an owner passed to the constructor | Remove the argument and pass the auth per call |
| `owner_id= doesn't match the signed-in user` | `owner_id=` differs from `UserContextAuth.user_id` | Drop `owner_id=` |
| `belongs to another owner` | The `session_id` was first used by another owner | Use a new `session_id` for this user, or `end_session` the old one |
| `was released; the user's next visit needs a new` | A call, tool or hook used an auth after `release(auth)` | Build a new auth for the returning user |
| `is closed` | A call after `close()` | Build a new adapter |
| `login_url is outside the allowlist` | `login_url` has a scheme, path or port, or isn't a `*.salesforce.com` host | Use a bare host such as `acme.my.salesforce.com` |
| `ContextAuth requires aid=` / `ContextAuth requires xid=` / `ApiKeyAuth requires aid=` / `ApiKeyAuth requires xid=` | Empty `aid` or `xid` | Pass both |
| `ApiKeyAuth requires a non-empty api_key` | Empty API key | Pass the key |
| `ApiKeyAuth requires an explicit secret_server_url` | No secret-server URL | Pass `secret_server_url=` or set `AGENTIC_CONTEXT_SECRET_SERVER_URL` |
| `secret_server_url must be https://` | An `http://` URL | Use `https://` |
| `secret server returned a malformed credential bundle` / `an incomplete credential bundle` / `a login host outside the allowlist` | The secret server's response is missing fields or names a non-Salesforce host | Check the key and the secret server |
| `Client error '401 Unauthorized' for url 'https://secrets.example.com/api/secret'` (an `httpx.HTTPStatusError`) | The secret server rejected the key | Check the API key and URL |
| `returned no access_token after` | The token exchange returned no token three times. The text in parentheses is the server's reason. | Act on that reason. An unregistered `aid` is refused with `access_denied`. |
| `OAuth response returned` | The login response named an empty, `http://` or non-Salesforce instance URL | Check the org and login host |
| `Salesforce sign-in required` (a `ReauthRequired` error) | Salesforce rejected the user's refresh token | Send the user through sign-in again |
| `which is not installed. Install it with` | The framework SDK isn't installed | Run the `pip install` the message shows (also in [§1](#1-introduction)) |
| `make_get_context_pack_tool was already called on this adapter` | OpenAI: a second, different `valid_pack_ids` list | Use one list, or a second adapter |
| `requires use_async=True` | OpenAI in sync mode | Leave `use_async=True` |
| `a turn is already running on session` | Foundry: two concurrent turns on one session | Run the session's turns one at a time |
| `context_policy` in a `TypeError` | LangGraph: no such kwarg | Use `context_mode=` ([§4.10](#410-context-policies)) |

### HTTP 401

The SDK refreshes the token before it expires, and on a `401` it runs the
exchange again and retries once, so a transient `401` fixes itself.

If it persists, the exchange worked but Beacon rejected the token. Background
deliveries log one `ERROR` line such as
`_deliver: dropping 3 record(s) after 1 attempt(s) — ingestion failed: HTTP 401`
followed by the response body, and reads such as `get_context()` return `None`.
Ask your Salesforce admin to confirm that the Connected App user may use this
agent and dataspace.

Wrong credentials don't produce a Beacon `401`. The token exchange itself
fails (`httpx.HTTPStatusError` or one of the `ValueError`s above) on the first
call made with that auth. Fix the values and build a new auth.

### `get_context()` returns `None` or empty `userContext`

Reads are best-effort: failures are logged as warnings and return `None`.
LangGraph reads context through injection and its recall tool instead of
`get_context()`.

| Cause | Fix |
|---|---|
| No session yet | Pass a `session_id`, or ingest a turn first ([§2.4](#24-lifecycle-rules-all-adapters)) |
| Wrong `agent_id` | Use the exact registered id |
| Wrong owner | Context is keyed on the owner (`xid` or `user_id`). Use the same `xid` for every call for a customer. |
| Nothing ingested yet for this owner | Ingest at least one turn |
| Auth failing | See the tables above and the warning in the logs |

### Records not appearing

| Check | Fix |
|---|---|
| `agent_id` | Must match exactly (case sensitive) |
| `dataspace` | `dataspace=`, then `CDP_DATASPACE` (not Foundry), then `"default"` |
| Owner | Entries are attributed to the auth's owner |
| `close()` | Delivery runs in the background. `await adapter.close()` (LangGraph: leave `async with adapter:`) before the process exits. |
| OpenAI | `await hooks.flush()` after every run |
| ADK | `bind_auth` before the first turn. Otherwise the logs show `no auth is bound to it`. |
| Logs | Failures are logged at `ERROR` as `_deliver: dropping` (retries exhausted) or `ingest(): dropping` (the session already has 1000 deliveries pending). LangGraph also reports them through `ingestion_callbacks=`. |

### Debug logging

The core logs under `agentic_context`. Each adapter has its own logger:

```python
import logging

logging.basicConfig(level=logging.INFO)
for name in (
    "agentic_context",
    "agentic_context_claude",
    "agentic_context_langgraph",
    "agentic_context_adk",
    "agentic_context_openai",
    "agentic_context_foundry",
):
    logging.getLogger(name).setLevel(logging.DEBUG)
```
