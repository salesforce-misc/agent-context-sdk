# Authentication

Each call an adapter makes to Beacon (the Salesforce Data Cloud service that
stores agent conversations and serves customer context) runs **as one end user**. You give the SDK
that user's auth object on the call (`auth=`, or `bind_auth` on Google ADK).
The SDK gets a Data Cloud access token, finds your Beacon URL, and refreshes
the token.
Adapters never take credentials in their constructors.

This doc covers the two auth types:

- **`UserContextAuth`**: the end user is a **Salesforce user** who signs in.
- **`ContextAuth`**: the end user is **your customer**, and your backend acts for
  them with a Connected App.

[`ApiKeyAuth`](#7-also-available-apikeyauth), a variant of `ContextAuth` for
platform-provisioned keys, is covered at the end.

## Contents

1. [Choose an auth type](#1-choose-an-auth-type)
2. [How the token exchange works](#2-how-the-token-exchange-works)
3. [`ContextAuth`: Connected App acting for your customers](#3-contextauth-connected-app-acting-for-your-customers)
4. [`UserContextAuth`: signed-in Salesforce users](#4-usercontextauth-signed-in-salesforce-users)
5. [Passing auth to an adapter](#5-passing-auth-to-an-adapter)
6. [Lifecycle rules](#6-lifecycle-rules)
7. [Also available: `ApiKeyAuth`](#7-also-available-apikeyauth)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Choose an auth type

| | `UserContextAuth` | `ContextAuth` |
|---|---|---|
| Your end users are | Salesforce users of the org (employees, partners) | Your own customers, who have no Salesforce login |
| Who signs in | The user, in their browser (OAuth code + PKCE) | Nobody. Your backend signs a JWT with a Connected App key. |
| Whose identity the calls run as | That user's own Salesforce identity and permissions | The Connected App's integration user, scoped to the customer |
| Owner (whose context) | `auth.user_id` (the user's Salesforce id, e.g. `005xx000001X8UzAAK`) | `xid=` you pass (your customer id) |
| Default `owner_type` | `"employee"` | `"individual"` |
| Secrets your app holds | ECA consumer key (+ secret for a backend) and each user's refresh token | Connected App private key |
| Instances | One per signed-in user | One per customer (`xid`) |

Both types need `aid=`, your Beacon-registered agent id (the same value as the
adapter's `agent_id`).

---

## 2. How the token exchange works

```mermaid
sequenceDiagram
    participant App as Your app (adapter call with auth=)
    participant SF as Salesforce login host
    participant DC as Data Cloud token exchange
    participant Beacon
    App->>SF: Step 1: Salesforce login, JWT bearer (ContextAuth)<br/>or refresh_token grant (UserContextAuth)
    SF-->>App: Salesforce access token + instance_url
    App->>DC: Step 2: exchange for a Data Cloud token (aid, xid / user)
    DC-->>App: Data Cloud token + Beacon base_url
    App->>Beacon: API call with the Data Cloud token
```

- The exchange runs **lazily**, on the first call that uses an auth. Building an
  auth makes no network call.
- The token is refreshed 5 minutes before it expires. On a Beacon `401`, the SDK
  re-runs the exchange and retries the request once.
- You never handle tokens or `base_url` yourself.

---

## 3. `ContextAuth`: Connected App acting for your customers

### Setup (once, in Salesforce)

1. In Setup, open App Manager and create a new Connected App.
2. Enable OAuth and add the scopes `cdp_ingest_api cdp_profile_api cdp_query_api`.
3. Choose **Use digital signatures** and upload the certificate of an RSA key
   pair you generate (`openssl req -x509 -newkey rsa:2048 -nodes -keyout server.key -out server.crt`).
4. Pre-authorize the integration user (the `subject`) for the app.

### Build one per customer

```python
import os
from pathlib import Path
from agentic_context import ContextAuth

PRIVATE_KEY = Path("server.key").read_text()   # in production, load from your secret store

auth = ContextAuth(
    private_key=PRIVATE_KEY,              # PEM RSA private key
    consumer_key=os.environ["SF_CONSUMER_KEY"],  # Connected App consumer key
    subject="integration@acme.com",       # integration user's username (JWT subject)
    login_url="acme.my.salesforce.com",   # bare host; test orgs: login.test.salesforce.com
    aid="support-bot",                    # registered agent id
    xid="cust-42",                        # your customer = the owner
)
```

| Argument | Required | Notes |
|---|---|---|
| `private_key`, `consumer_key`, `subject`, `login_url` | yes | Connected App credentials. `login_url` must be a bare `*.salesforce.com` host: no scheme, path or port. |
| `aid` | yes | Beacon-registered agent id. An unknown id is refused with `access_denied`. |
| `xid` | yes | The customer the calls act for. It becomes the owner, and the customer's context is keyed on it. |
| `token_ttl` | no | Requested JWT lifetime in seconds (default `3600`) |

All arguments are keyword-only. An empty `aid` or `xid` raises `ValueError`.

> **Keep the private key secret.** Never commit it or bake it into an image. Load
> it from a secret manager or a mounted file at runtime.

**Configuration used by the framework guides.** The complete examples in
[`adapters/`](adapters/) read these from the environment. They are **your
app's** settings: the SDK itself doesn't read them. Rename them freely.

| Variable | Value |
|---|---|
| `SF_PRIVATE_KEY_FILE` | Path to the PEM private key |
| `SF_CONSUMER_KEY` | Connected App consumer key |
| `SF_INTEGRATION_USER` | Integration user's username (the JWT subject) |
| `SF_LOGIN_HOST` | Bare login host, for example `acme.my.salesforce.com` |

### Serving many customers

Cache one instance per customer and reuse it. Instances that share the same
Connected App credentials also **share step 1** (the Salesforce JWT login). Only step 2 (the
Data Cloud exchange) runs per customer, so a thousand customers don't mean a
thousand logins.

```python
_auths: dict[str, ContextAuth] = {}

def auth_for(customer_id: str) -> ContextAuth:
    if customer_id not in _auths:
        _auths[customer_id] = ContextAuth(
            private_key=PRIVATE_KEY,
            consumer_key=os.environ["SF_CONSUMER_KEY"],
            subject=os.environ["SF_INTEGRATION_USER"],
            login_url=os.environ["SF_LOGIN_HOST"],
            aid="support-bot",
            xid=customer_id,
        )
    return _auths[customer_id]

async def on_logout(customer_id: str) -> None:
    if (auth := _auths.pop(customer_id, None)) is not None:
        await adapter.release(auth)
```

> Take `xid` from your authenticated session (cookie, JWT, middleware), never
> from the model or the chat text.

---

## 4. `UserContextAuth`: signed-in Salesforce users

Calls run as the signed-in user, so data access and audit follow that user's
identity. There are two ways to sign users in:

| | Local sign-in: `login()` | Backend-hosted: `authorization_request` / `redeem_code` |
|---|---|---|
| Fits | CLI, notebook, desktop: one person on their own machine | Web app or chat backend serving many users |
| Who receives the OAuth callback | The SDK, on `http://localhost:53682/callback` | Your backend, at a `redirect_uri` you choose |
| ECA client | Public (consumer key only, "Require secret" off) | Confidential (with secret) recommended |

### 4.1 Local sign-in

**ECA setup:**
- callback URL `http://localhost:53682/callback`
- web-server flow enabled, "Require secret" **off**
- scopes `api refresh_token cdp_ingest_api`

```python
import os
from agentic_context import UserContextAuth

auth = UserContextAuth.login(
    consumer_key=os.environ["SF_CONSUMER_KEY"],
    login_url=os.environ["SF_LOGIN_HOST"],    # bare host, My Domain recommended
    aid="support-bot",
)
print(auth.user_id)                           # e.g. "005xx000001X8UzAAK": the owner
```

`login()` opens the browser and blocks until the callback arrives (default
`timeout=300` seconds). It takes `port=` if `53682` is taken, and the registered
callback URL must use the same port. Don't use it on a server.

The refresh token lives only in this process. To keep it across runs, pass
`on_refresh_token=` a function that takes the token and saves it. It is called
with the first token and every rotated one.

### 4.2 Backend-hosted sign-in

**ECA setup:**
- callback URL `https://<your-backend>/oauth/callback`
- scopes `api refresh_token cdp_ingest_api`
- "Require secret for Web Server Flow" **on**, "Require PKCE" **on**
- users pre-authorized by profile or permission set

Use the org's My Domain host as `login_url`.

A FastAPI example. It uses Starlette's signed session cookie
(`pip install fastapi itsdangerous`) both to bind each sign-in to the browser
that started it and to remember the signed-in user:

```python
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from agentic_context import (
    FileLoginStateStore, FileRefreshTokenStore, ReauthRequired, UserContextAuth,
)

ECA = dict(consumer_key=os.environ["SF_CONSUMER_KEY"], login_url=os.environ["SF_LOGIN_HOST"])
CONSUMER_SECRET = os.environ["SF_CONSUMER_SECRET"]
CALLBACK = "https://chat.example.com/oauth/callback"
login_states = FileLoginStateStore("./.state")       # one-time login state (5 min TTL)
token_store = FileRefreshTokenStore("./.tokens")     # plaintext: dev/demo only
app = FastAPI()
app.add_middleware(
    SessionMiddleware, secret_key=os.environ["APP_SESSION_SECRET"],
    https_only=True, same_site="lax",
)


@app.get("/oauth/login")
def oauth_login(request: Request):
    req = UserContextAuth.authorization_request(**ECA, redirect_uri=CALLBACK)
    login_states.save(req)                           # keeps state + PKCE verifier server-side
    request.session["oauth_state"] = req.state       # binds this sign-in to this browser
    return RedirectResponse(req.url)


@app.get("/oauth/callback")
async def oauth_callback(code: str, state: str, request: Request):
    if request.session.pop("oauth_state", None) != state:   # another browser started it
        return JSONResponse({"error": "invalid_state"}, status_code=400)
    tx = login_states.consume(state)                 # None if unknown, expired or reused
    if tx is None:
        return JSONResponse({"error": "invalid_state"}, status_code=400)
    login = await UserContextAuth.aredeem_code(
        **ECA, consumer_secret=CONSUMER_SECRET, code=code, state=state,
        expected_state=tx.state, code_verifier=tx.code_verifier,
        redirect_uri=tx.redirect_uri, client_ip=request.client.host,
    )
    token_store.save(login.org_id, login.user_id, login.refresh_token)
    request.session["user"] = [login.org_id, login.user_id]   # the signed-in user
    return RedirectResponse("/")


_auths: dict[tuple[str, str], UserContextAuth] = {}

def auth_for(org_id: str, user_id: str) -> UserContextAuth:
    """One auth per signed-in user, reused across their requests."""
    key = (org_id, user_id)
    if key not in _auths:
        _auths[key] = UserContextAuth.from_store(
            token_store, org_id=org_id, user_id=user_id,
            **ECA, consumer_secret=CONSUMER_SECRET, aid="support-bot",
        )
    return _auths[key]


@app.exception_handler(ReauthRequired)
async def reauth_required(request: Request, exc: ReauthRequired):
    # The rejected refresh token was already deleted from the store.
    return JSONResponse({"error": "reauth_required", "login_url": "/oauth/login"}, status_code=401)
```

`SF_CONSUMER_SECRET` is the Connected App's consumer secret, and
`APP_SESSION_SECRET` is a long random string your app uses to sign its session
cookie. Like the other `SF_*` settings, the SDK doesn't read them itself.

Chat routes read `org_id, user_id = request.session["user"]` and call the
shared adapter with `auth=auth_for(org_id, user_id)`.

### 4.3 Stores

| Interface | Methods | Built-in |
|---|---|---|
| `LoginStateStore` | `save(request)`, `consume(state)` | `InMemoryLoginStateStore`, `FileLoginStateStore` |
| `RefreshTokenStore` | `load(org, user)`, `save(org, user, token)`, `delete(org, user, *, if_token=None)` | `InMemoryRefreshTokenStore`, `FileRefreshTokenStore` |

- `consume()` returns a login at most once, before it expires. That is the
  replay guard, so a custom store must claim the row atomically (for example
  Redis `GETDEL`).
- The store doesn't know which browser started a sign-in. Binding the state to
  the browser, as the example does with its session cookie, is what stops login
  CSRF. Check that binding before you call `consume()`.
- The built-in stores are for single-process demos. The file stores write
  **plaintext** files with mode 0600. In production, implement the methods over
  your own database and encrypt refresh tokens at rest.
- `from_store` re-reads the token before each refresh and writes rotated tokens
  back. Several replicas can share one store safely.

### 4.4 `ReauthRequired`

The SDK raises `ReauthRequired` when the user's grant is gone: the refresh
token expired or was revoked, the user was deactivated, or the authorization
code was reused. It is never retried. Send the browser back through login.
Other OAuth errors, such as `invalid_client`, raise `httpx.HTTPStatusError`.

---

## 5. Passing auth to an adapter

Build **one adapter** for the whole app and pass the user's auth per call:

| Adapter | Where `auth=` goes |
|---|---|
| Claude | `apply_to(options, session_id=sid, auth=auth)`, `hooks(sid, auth=auth)`, and every read or ingest method |
| LangGraph | `run(text, session_id=sid, auth=auth)`, `stream(inputs, sid, auth=auth)`, `ingest(records, auth=auth)` |
| Google ADK | `await adapter.bind_auth(session_id, auth)` before the session's turn |
| OpenAI | `instructions_provider(base=prompt, session_id=sid, auth=auth)`, `default_tools(sid, auth=auth)`, `run_hooks(sid, user_input=text, auth=auth)` |
| Foundry | `run(agent, text, session=session, auth=auth)` / `stream(agent, text, session=session, auth=auth)`. Use `bind_auth(sid, auth)` before a direct `agent.run()`. |

The full per-method list is in
[API_REFERENCE.md](API_REFERENCE.md#22-where-auth-goes).

`UserContextAuth` and `ContextAuth` are interchangeable at every one of these
call sites.

---

## 6. Lifecycle rules

```mermaid
flowchart LR
    A[App start:<br/>ONE adapter] --> B[User arrives:<br/>ONE auth per user]
    B --> C[Each turn:<br/>call with auth=]
    C --> C
    C --> D[Conversation over:<br/>end_session sid]
    D --> C
    D --> E[User logs out:<br/>release auth]
    E --> F[Shutdown:<br/>close]
```

- **Reuse one auth object per user.** Connections are keyed by the auth object.
  If you build a new auth on every request, each one runs a new exchange.
- **One session has one owner.** The first call on a `session_id` binds that
  session to its owner. Another owner on it raises `ValueError`. The same user on
  a new auth object (after signing in again) is fine.
- **`end_session(session_id)`** frees the id and its per-session state. It does
  not release the auth.
- **`release(auth)` is final.** It flushes and closes that user's connection.
  Afterwards the auth object is refused (`RuntimeError`), including by hooks and
  tools built with it. A returning user needs a new auth.
- **`close()`** at shutdown releases everyone.
- **An `owner_id=` passed with a call:** with `UserContextAuth` it must equal
  `auth.user_id`, otherwise `ValueError`. With `ContextAuth` it is ignored.

---

## 7. Also available: `ApiKeyAuth`

`ApiKeyAuth` is for platforms that give you an API key instead of a private key.
The SDK fetches the Connected App bundle from a secret server, then behaves
exactly like `ContextAuth`:

```python
from agentic_context import ApiKeyAuth

auth = ApiKeyAuth(
    "<api key>", aid="support-bot", xid="cust-42",
    secret_server_url="https://<secret-manager-host>",   # or AGENTIC_CONTEXT_SECRET_SERVER_URL
)
```

There is no default secret-server host. If neither the argument nor the env var
is set, the first call fails, and the URL must be `https://`. Each key maps to
one agent. Details are in
[API_REFERENCE.md §2.3](API_REFERENCE.md#23-apikeyauth).

---

## 8. Troubleshooting

| Error message contains | Cause | Fix |
|---|---|---|
| `TypeError: unexpected keyword argument 'auth'` (or `'private_key'`, `'owner_id'`) on an adapter constructor | Credentials passed to a constructor | Pass `auth=` per call |
| `ValueError`: `auth= is required` | Call without auth (ADK/Foundry: session not bound) | Pass `auth=` or `bind_auth` first |
| `ValueError: login_url is outside the allowlist` | Scheme, path or port in `login_url`, or not `*.salesforce.com` | Use a bare host, e.g. `acme.my.salesforce.com` |
| `returned no access_token`, or `access_denied` | `aid` not registered, or not allowed for this user or app | Use the exact registered agent id |
| `invalid subject token` from the Data Cloud exchange | Org setup: the user lacks the Data Cloud permission set, the app is missing scopes, or Data Cloud isn't enabled for the org | Ask your Salesforce admin |
| `httpx.HTTPStatusError` from the login host | Wrong consumer key or secret, cert not uploaded, user not pre-authorized | Fix the Connected App / ECA settings |
| `ReauthRequired` | `UserContextAuth` grant gone | Send the user through login again |
| `ValueError: owner_id= doesn't match the signed-in user` | `owner_id=` passed with a different user's `UserContextAuth` | Drop `owner_id=` |
| `ValueError`: `belongs to another owner` | Session id reused across users | New `session_id`, or `end_session` first |
| `RuntimeError`: `was released` | Auth used after `release(auth)` | Build a new auth |
| `OSError` naming port 53682 | Port busy during `login()` | Pass `port=` and register that callback URL |
| Persistent `401` from Beacon | Token is valid but not permitted for this agent or dataspace | Check the agent and dataspace grants with your admin |
