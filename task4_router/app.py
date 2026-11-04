"""HTTP front-end for the router.

POST /v1/completions
    Authorization: Bearer <tenant api key>
    {"prompt": "...", "max_tokens": 128, "model": "optional"}

Run:  uvicorn app:app --port 8082 (env: PRIMARY_URL, FALLBACK_URL, LIMITER_DB)
"""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from limiter import SlidingWindowLimiter
from router import (
    ERR_INTERNAL,
    CompletionRequest,
    GatewayError,
    HttpProvider,
    ModelRouter,
    Provider,
)

log = logging.getLogger("llm-gateway")


class CompletionBody(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=100_000)
    model: str | None = None


def error_response(err: GatewayError, request_id: str) -> JSONResponse:
    headers = {"X-Request-ID": request_id}
    if err.retry_after_s is not None:
        headers["Retry-After"] = str(err.retry_after_s)
    return JSONResponse(err.payload(request_id), status_code=err.status, headers=headers)


def create_app(
    primary: Provider | None = None,
    fallback: Provider | None = None,
    *,
    limiter: SlidingWindowLimiter | None = None,
    primary_timeout_s: float = 3.0,
) -> FastAPI:
    primary = primary or HttpProvider("primary", os.environ.get("PRIMARY_URL", "http://127.0.0.1:9201/v1/completions"))
    fallback = fallback or HttpProvider("fallback", os.environ.get("FALLBACK_URL", "http://127.0.0.1:9202/v1/completions"))
    limiter = limiter or SlidingWindowLimiter(os.environ.get("LIMITER_DB", "limiter.sqlite3"))
    router = ModelRouter(primary, fallback, limiter, primary_timeout_s=primary_timeout_s)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await limiter.open()
        try:
            yield
        finally:
            await limiter.close()

    app = FastAPI(title="LLM Gateway Router", lifespan=lifespan)
    app.state.router = router

    @app.post("/v1/completions")
    async def completions(request: Request) -> JSONResponse:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        try:
            auth = request.headers.get("authorization", "")
            scheme, _, api_key = auth.partition(" ")
            if scheme.lower() != "bearer" or not api_key.strip():
                raise GatewayError(401, "authentication_required", "A Bearer API key is required.")
            api_key = api_key.strip()

            try:
                body = CompletionBody.model_validate(await request.json())
            except (ValidationError, ValueError):
                raise GatewayError(400, "invalid_request", "Body must be JSON with a non-empty 'prompt'.") from None

            result = await router.complete(
                api_key, CompletionRequest(body.prompt, body.max_tokens, body.model), request_id
            )
            return JSONResponse(
                {"text": result.response.text, "request_id": request_id},
                headers={
                    "X-Request-ID": request_id,
                    "X-Gateway-Served-By": result.served_by,
                    "X-RateLimit-Remaining-Tokens": str(result.remaining_tokens),
                },
            )
        except GatewayError as err:
            return error_response(err, request_id)
        except Exception:
            # Last line of defence: log everything server-side, tell the client nothing.
            log.exception("[%s] unhandled error", request_id)
            return error_response(GatewayError(500, *ERR_INTERNAL), request_id)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app() if os.environ.get("GATEWAY_AUTOSTART", "1") == "1" else None  # type: ignore[assignment]
