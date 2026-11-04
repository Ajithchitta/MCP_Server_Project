"""Task 3: LLM gateway endpoint with a streaming PII guardrail.

POST /v1/chat/completions -> forwards to the configured provider (always with stream=true)
and relays the SSE response with e-mails, SSNs and card numbers replaced by [REDACTED].

Run:  uvicorn gateway:app --port 8081   (env: UPSTREAM_URL, UPSTREAM_API_KEY)
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from pipeline import redact_event_stream

log = logging.getLogger("llm-gateway")


def gateway_error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"type": code, "message": message}}, status_code=status)


def create_app(
    upstream_url: str | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
) -> FastAPI:
    url = upstream_url or os.environ.get("UPSTREAM_URL", "http://127.0.0.1:9100/v1/chat/completions")
    key = api_key or os.environ.get("UPSTREAM_API_KEY")
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0))
    app = FastAPI(title="LLM Gateway")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return gateway_error(400, "invalid_request", "Request body must be valid JSON")
        if not isinstance(body, dict):
            return gateway_error(400, "invalid_request", "Request body must be a JSON object")

        body["stream"] = True  # the guardrail works on streams; upstream is always asked to stream
        headers = {"content-type": "application/json", "accept": "text/event-stream"}
        if key:
            headers["authorization"] = f"Bearer {key}"

        try:
            upstream = await http.send(http.build_request("POST", url, json=body, headers=headers), stream=True)
        except httpx.HTTPError as exc:
            log.error("upstream connect failed: %s", type(exc).__name__)
            return gateway_error(502, "upstream_unavailable", "The model provider is unavailable")

        if upstream.status_code != 200:
            await upstream.aclose()
            log.warning("upstream returned %s", upstream.status_code)
            status = 429 if upstream.status_code == 429 else 502
            return gateway_error(status, "upstream_error", "The model provider returned an error")

        async def body_stream() -> AsyncIterator[bytes]:
            try:
                async for piece in redact_event_stream(upstream.aiter_raw()):
                    yield piece
            except httpx.HTTPError as exc:
                # Mid-stream failure: the status line is long gone, so end with a sanitized SSE error.
                log.error("upstream stream failed: %s", type(exc).__name__)
                yield b'data: {"error":{"type":"upstream_error","message":"Stream interrupted"}}\n\n'
            finally:
                await upstream.aclose()  # also runs when the client disconnects

        return StreamingResponse(
            body_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app() if os.environ.get("GATEWAY_AUTOSTART", "1") == "1" else None  # type: ignore[assignment]
