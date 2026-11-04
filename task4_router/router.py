"""Resilient model router: rate limit -> primary provider -> (429 | timeout | 5xx) -> fallback.

Design notes
  * Tokens are reserved ONCE per request, before any provider is called. A failover does not
    double-charge the tenant, and a request that ends in failure is refunded.
  * The primary call runs under `asyncio.timeout`. On expiry the call is *cancelled* before the
    fallback starts, so a late primary answer can never be used (no double-answer race).
  * Every failure that leaves this module is a `GatewayError` carrying a fixed, sanitized
    payload. Upstream exception text, status bodies, hostnames and stack traces are logged
    server-side under a request id and never copied into a response.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from limiter import Denied, SlidingWindowLimiter

log = logging.getLogger("llm-router")

PRIMARY_TIMEOUT_S = 3.0  # spec: fail over after 3000 ms
FALLBACK_TIMEOUT_S = 10.0
DEFAULT_MAX_TOKENS = 256


# ---------------------------------------------------------------- provider contract


@dataclass
class CompletionRequest:
    prompt: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    model: str | None = None

    def estimated_tokens(self) -> int:
        # ~4 chars per token for the prompt, plus the most the model may generate.
        return (len(self.prompt) + 3) // 4 + self.max_tokens


@dataclass
class CompletionResponse:
    text: str
    total_tokens: int | None = None  # provider-reported usage, when available
    raw: dict[str, Any] = field(default_factory=dict)


class ProviderError(Exception):
    """Base for provider failures. `str(exc)` is for server logs only."""


class ProviderRateLimited(ProviderError):
    pass


class ProviderUnavailable(ProviderError):  # 5xx, connection errors
    pass


class ProviderRejected(ProviderError):  # other 4xx: the request itself is bad, retrying elsewhere won't help
    pass


class Provider(Protocol):
    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResponse: ...


class HttpProvider:
    """Calls an OpenAI-style /completions endpoint, translating HTTP failures to ProviderError."""

    def __init__(self, name: str, url: str, api_key: str | None = None, client: httpx.AsyncClient | None = None):
        self.name = name
        self._url = url
        self._key = api_key
        self._client = client or httpx.AsyncClient()

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        headers = {"authorization": f"Bearer {self._key}"} if self._key else {}
        body = {"model": request.model, "prompt": request.prompt, "max_tokens": request.max_tokens}
        try:
            # No client-side timeout here: the router owns the deadline and cancels us.
            resp = await self._client.post(self._url, json=body, headers=headers, timeout=None)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"{self.name}: {type(exc).__name__}: {exc}") from exc
        if resp.status_code == 429:
            raise ProviderRateLimited(f"{self.name}: 429")
        if resp.status_code >= 500:
            raise ProviderUnavailable(f"{self.name}: HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 400:
            raise ProviderRejected(f"{self.name}: HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        text = data.get("choices", [{}])[0].get("text", "")
        return CompletionResponse(text=text, total_tokens=(data.get("usage") or {}).get("total_tokens"), raw=data)


# ---------------------------------------------------------------- gateway errors


class GatewayError(Exception):
    """An error safe to show to a client. Only the fields below ever reach the response."""

    def __init__(self, status: int, type_: str, message: str, *, retry_after_s: int | None = None):
        super().__init__(type_)
        self.status = status
        self.type = type_
        self.message = message
        self.retry_after_s = retry_after_s

    def payload(self, request_id: str) -> dict[str, Any]:
        err: dict[str, Any] = {"type": self.type, "message": self.message, "request_id": request_id}
        if self.retry_after_s is not None:
            err["retry_after_seconds"] = self.retry_after_s
        return {"error": err}


ERR_RATE_LIMITED = ("rate_limit_exceeded", "Token rate limit exceeded for this API key.")
ERR_TOO_LARGE = ("request_too_large", "Request exceeds the maximum tokens allowed per minute.")
ERR_UNAVAILABLE = ("upstream_unavailable", "The model provider is currently unavailable.")
ERR_TIMEOUT = ("upstream_timeout", "The model provider did not respond in time.")
ERR_INVALID = ("invalid_request", "The model provider rejected the request.")
ERR_INTERNAL = ("internal_error", "An internal error occurred.")


# ---------------------------------------------------------------- router


@dataclass
class RoutedResult:
    response: CompletionResponse
    served_by: str  # "primary" | "fallback"
    remaining_tokens: int


class ModelRouter:
    def __init__(
        self,
        primary: Provider,
        fallback: Provider,
        limiter: SlidingWindowLimiter,
        *,
        primary_timeout_s: float = PRIMARY_TIMEOUT_S,
        fallback_timeout_s: float = FALLBACK_TIMEOUT_S,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.limiter = limiter
        self.primary_timeout_s = primary_timeout_s
        self.fallback_timeout_s = fallback_timeout_s

    async def complete(self, api_key: str, request: CompletionRequest, request_id: str | None = None) -> RoutedResult:
        rid = request_id or uuid.uuid4().hex[:12]

        # ---- 1. rate limit (reserve before spending upstream money)
        decision = await self.limiter.reserve(api_key, request.estimated_tokens())
        if isinstance(decision, Denied):
            if decision.too_large:
                raise GatewayError(413, *ERR_TOO_LARGE)
            retry_s = max(1, -(-decision.retry_after_ms // 1000))  # ceil to whole seconds
            raise GatewayError(429, *ERR_RATE_LIMITED, retry_after_s=retry_s)

        # ---- 2. call providers; any exit that is not a success refunds the reservation
        try:
            response, served_by = await self._call_with_failover(request, rid)
        except BaseException:  # includes CancelledError (client went away)
            await asyncio.shield(self.limiter.release(decision.id))
            raise

        if response.total_tokens is not None:
            await self.limiter.adjust(decision.id, response.total_tokens)
        return RoutedResult(response, served_by, decision.remaining)

    # ------------------------------------------------------------------ failover

    async def _call_with_failover(self, request: CompletionRequest, rid: str) -> tuple[CompletionResponse, str]:
        try:
            return await self._attempt(self.primary, request, self.primary_timeout_s), "primary"
        except ProviderRejected as exc:
            log.warning("[%s] primary rejected request: %s", rid, exc)
            raise GatewayError(400, *ERR_INVALID) from None
        except (ProviderRateLimited, ProviderUnavailable, asyncio.TimeoutError) as exc:
            reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else str(exc)
            log.warning("[%s] primary failed (%s); failing over", rid, reason)
            primary_failure = exc
        except Exception:
            log.exception("[%s] unexpected primary error", rid)
            raise GatewayError(500, *ERR_INTERNAL) from None

        try:
            return await self._attempt(self.fallback, request, self.fallback_timeout_s), "fallback"
        except ProviderRejected as exc:
            log.warning("[%s] fallback rejected request: %s", rid, exc)
            raise GatewayError(400, *ERR_INVALID) from None
        except asyncio.TimeoutError:
            log.error("[%s] fallback timed out after primary failure: %r", rid, primary_failure)
            raise GatewayError(504, *ERR_TIMEOUT) from None
        except ProviderRateLimited as exc:
            log.error("[%s] fallback rate limited too: %s", rid, exc)
            raise GatewayError(503, *ERR_UNAVAILABLE, retry_after_s=1) from None
        except ProviderUnavailable as exc:
            log.error("[%s] fallback unavailable: %s", rid, exc)
            raise GatewayError(502, *ERR_UNAVAILABLE) from None
        except Exception:
            log.exception("[%s] unexpected fallback error", rid)
            raise GatewayError(500, *ERR_INTERNAL) from None

    @staticmethod
    async def _attempt(provider: Provider, request: CompletionRequest, timeout_s: float) -> CompletionResponse:
        """Run one provider call under a hard deadline. On expiry the call is cancelled and
        awaited to completion, so nothing it produces afterwards can leak into the response."""
        async with asyncio.timeout(timeout_s):
            return await provider.complete(request)
