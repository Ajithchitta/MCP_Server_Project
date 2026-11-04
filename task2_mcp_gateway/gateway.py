"""Task 2: MCP security gateway.

An HTTP reverse proxy that sits between an MCP client and a downstream MCP server.

  * Authenticates `Authorization: Bearer <token>` and resolves it to a role.
  * `tools/list` and every other method is forwarded untouched.
  * `tools/call` for a tool named `admin_*` requires role == "admin". Otherwise the
    gateway answers with JSON-RPC error -32001 itself and never contacts downstream.

Run:  uvicorn gateway:app --port 8080   (env: DOWNSTREAM_URL, GATEWAY_TOKENS)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

log = logging.getLogger("mcp-gateway")

# JSON-RPC / gateway error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
INVALID_PARAMS = -32602
UNAUTHORIZED_TOOL_CALL = -32001  # required by the assessment
AUTH_REQUIRED = -32002
DOWNSTREAM_UNAVAILABLE = -32003

ADMIN_PREFIX = "admin_"
ROLE_ADMIN = "admin"

# Headers that must not be copied hop-by-hop (or that httpx must recompute).
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailers", "transfer-encoding", "upgrade", "host", "content-length", "content-encoding",
}

DEFAULT_TOKENS = {"admin-token": "admin", "viewer-token": "viewer"}


def load_tokens() -> dict[str, str]:
    raw = os.environ.get("GATEWAY_TOKENS")
    return json.loads(raw) if raw else dict(DEFAULT_TOKENS)


# ---------------------------------------------------------------- JSON-RPC helpers


def rpc_error(code: int, message: str, req_id: Any = None, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def extract_bearer(header: str | None) -> str | None:
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def is_admin_tool(name: str) -> bool:
    # casefold + strip so " ADMIN_x" cannot be used to dodge the check by a lenient downstream.
    return name.strip().casefold().startswith(ADMIN_PREFIX)


def authorize(message: Any, role: str) -> dict[str, Any] | None:
    """Return a JSON-RPC error response if `message` must be blocked, else None."""
    if not isinstance(message, dict):
        return rpc_error(INVALID_REQUEST, "Invalid Request")
    if message.get("jsonrpc") != "2.0":
        return rpc_error(INVALID_REQUEST, "Invalid Request", message.get("id"))
    if "method" not in message:
        # A client->server *response* (to a server-initiated request) has result/error and
        # nothing to authorize; anything else without a method is malformed.
        if "result" in message or "error" in message:
            return None
        return rpc_error(INVALID_REQUEST, "Invalid Request", message.get("id"))
    if not isinstance(message["method"], str):
        return rpc_error(INVALID_REQUEST, "Invalid Request", message.get("id"))
    if message["method"] != "tools/call":
        return None

    req_id = message.get("id")
    params = message.get("params")
    name = params.get("name") if isinstance(params, dict) else None
    if not isinstance(name, str):
        return rpc_error(INVALID_PARAMS, "tools/call requires params.name (string)", req_id)
    if is_admin_tool(name) and role != ROLE_ADMIN:
        log.warning("blocked role=%s tool=%s", role, name)
        return rpc_error(UNAUTHORIZED_TOOL_CALL, "Unauthorized Tool Call", req_id)
    return None


def is_notification(message: Any) -> bool:
    return isinstance(message, dict) and "id" not in message and "method" in message


# ---------------------------------------------------------------- app factory


def create_app(
    downstream_url: str | None = None,
    *,
    tokens: dict[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
) -> FastAPI:
    downstream = downstream_url or os.environ.get("DOWNSTREAM_URL", "http://127.0.0.1:9000/mcp")
    token_roles = tokens if tokens is not None else load_tokens()
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))

    app = FastAPI(title="MCP Security Gateway")

    @app.on_event("shutdown")
    async def _close() -> None:  # pragma: no cover
        if owns_client:
            await http.aclose()

    def forward_headers(request: Request, role: str) -> dict[str, str]:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}
        headers.pop("authorization", None)  # the downstream trusts the gateway, not the client's token
        headers["x-gateway-role"] = role
        return headers

    async def post_downstream(body: bytes, headers: dict[str, str]) -> httpx.Response:
        return await http.post(downstream, content=body, headers=headers)

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        # ---- 1. authenticate
        token = extract_bearer(request.headers.get("authorization"))
        role = token_roles.get(token) if token else None
        if role is None:
            return JSONResponse(
                rpc_error(AUTH_REQUIRED, "Authentication required"),
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        # ---- 2. parse JSON-RPC
        raw = await request.body()
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse(rpc_error(PARSE_ERROR, "Parse error"), status_code=400)

        headers = forward_headers(request, role)
        is_batch = isinstance(payload, list)

        if is_batch and not payload:
            return JSONResponse(rpc_error(INVALID_REQUEST, "Invalid Request"), status_code=400)

        messages = payload if is_batch else [payload]

        # ---- 3. authorize every message; decide what to forward
        blocked: dict[int, dict[str, Any]] = {}
        for i, msg in enumerate(messages):
            err = authorize(msg, role)
            if err is not None:
                blocked[i] = err

        # Single request, blocked: answer locally. Notifications get no reply at all.
        if not is_batch and blocked:
            if is_notification(payload):
                return Response(status_code=202)
            status = 400 if blocked[0]["error"]["code"] in (INVALID_REQUEST, INVALID_PARAMS) else 200
            return JSONResponse(blocked[0], status_code=status)

        # Nothing blocked: forward the original bytes untouched, streaming the reply back.
        if not blocked:
            return await stream_passthrough(raw, headers)

        # Mixed batch: forward only the allowed messages, then merge replies in order.
        allowed = [m for i, m in enumerate(messages) if i not in blocked]
        local = [blocked[i] for i in sorted(blocked) if not is_notification(messages[i])]
        downstream_replies: list[Any] = []
        if allowed:
            try:
                resp = await post_downstream(json.dumps(allowed).encode(), {**headers, "content-type": "application/json"})
                if resp.content:
                    body = resp.json()
                    downstream_replies = body if isinstance(body, list) else [body]
            except (httpx.HTTPError, ValueError):
                return downstream_error(None)
        merged = _merge_batch(messages, blocked, downstream_replies)
        if not merged:
            return Response(status_code=202)
        return JSONResponse(merged)

    async def stream_passthrough(body: bytes, headers: dict[str, str]) -> Response:
        req = http.build_request("POST", downstream, content=body, headers=headers)
        try:
            upstream = await http.send(req, stream=True)
        except httpx.HTTPError as exc:
            log.error("downstream unreachable: %s", type(exc).__name__)
            return downstream_error(_first_id(body))

        out_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _HOP_BY_HOP}

        async def body_iter():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(body_iter(), status_code=upstream.status_code, headers=out_headers)

    def downstream_error(req_id: Any) -> JSONResponse:
        # Deliberately generic: never leak the downstream address or exception text.
        return JSONResponse(rpc_error(DOWNSTREAM_UNAVAILABLE, "Downstream MCP server unavailable", req_id), status_code=502)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


def _first_id(body: bytes) -> Any:
    try:
        data = json.loads(body)
    except ValueError:
        return None
    return data.get("id") if isinstance(data, dict) else None


def _merge_batch(
    messages: list[Any], blocked: dict[int, dict[str, Any]], downstream_replies: list[Any]
) -> list[Any]:
    """Order replies like the original batch; the gateway's own errors slot in by request id."""
    by_id = {r.get("id"): r for r in downstream_replies if isinstance(r, dict) and "id" in r}
    out: list[Any] = []
    for i, msg in enumerate(messages):
        if i in blocked:
            if not is_notification(msg):
                out.append(blocked[i])
        elif isinstance(msg, dict) and "id" in msg and msg["id"] in by_id:
            out.append(by_id[msg["id"]])
    return out


app = create_app() if os.environ.get("GATEWAY_AUTOSTART", "1") == "1" else None  # type: ignore[assignment]
