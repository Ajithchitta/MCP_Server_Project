"""A tiny mock MCP server speaking JSON-RPC over HTTP. Records every call it receives."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

TOOLS = [
    {"name": "get_status", "description": "Public status", "inputSchema": {"type": "object"}},
    {"name": "admin_reset_key", "description": "Rotate an API key", "inputSchema": {"type": "object"}},
]


def create_mock() -> FastAPI:
    app = FastAPI()
    app.state.received = []  # (headers, message) for every JSON-RPC message that arrives

    def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
        method, req_id = msg.get("method"), msg.get("id")
        if req_id is None:  # notification
            return None
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            name = msg["params"]["name"]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"ran {name}"}], "isError": False},
            }
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}

    @app.post("/mcp")
    async def mcp(request: Request) -> Response:
        payload = await request.json()
        batch = isinstance(payload, list)
        replies = []
        for msg in payload if batch else [payload]:
            app.state.received.append((dict(request.headers), msg))
            reply = handle(msg)
            if reply is not None:
                replies.append(reply)
        if not replies:
            return Response(status_code=202)
        return JSONResponse(replies if batch else replies[0])

    return app
