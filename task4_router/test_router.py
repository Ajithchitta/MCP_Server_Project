import asyncio
import logging
import time

import httpx
import pytest

import app as app_module
import router as router_module
from limiter import SlidingWindowLimiter
from router import (
    CompletionRequest,
    CompletionResponse,
    GatewayError,
    HttpProvider,
    ModelRouter,
    ProviderRateLimited,
    ProviderRejected,
    ProviderUnavailable,
)

KEY = "sk-tenant"


class FakeProvider:
    """Scriptable provider. `behavior` is an async callable or a canned exception/response."""

    def __init__(self, name, behavior=None):
        self.name = name
        self.behavior = behavior
        self.calls = 0
        self.cancelled = 0
        self.completed = 0

    async def complete(self, request):
        self.calls += 1
        try:
            b = self.behavior
            if callable(b):
                out = await b(request)
            else:
                out = b
            if isinstance(out, BaseException):
                raise out
            self.completed += 1
            return out or CompletionResponse(text=f"from {self.name}", total_tokens=100)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def slow(seconds, text="late answer"):
    async def run(_):
        await asyncio.sleep(seconds)
        return CompletionResponse(text=text, total_tokens=100)

    return run


@pytest.fixture
async def limiter(tmp_path):
    lim = SlidingWindowLimiter(str(tmp_path / "r.sqlite3"))
    await lim.open()
    yield lim
    await lim.close()


def make_router(primary, fallback, limiter, timeout=0.1):
    return ModelRouter(primary, fallback, limiter, primary_timeout_s=timeout, fallback_timeout_s=1.0)


REQ = CompletionRequest(prompt="hello world", max_tokens=100)


def test_default_primary_timeout_is_3000ms():
    assert router_module.PRIMARY_TIMEOUT_S == 3.0


# ---------------------------------------------------------------- happy path & failover


async def test_primary_success_does_not_touch_fallback(limiter):
    p, f = FakeProvider("p"), FakeProvider("f")
    res = await make_router(p, f, limiter).complete(KEY, REQ)
    assert res.served_by == "primary" and res.response.text == "from p"
    assert (p.calls, f.calls) == (1, 0)


async def test_429_from_primary_fails_over(limiter):
    p, f = FakeProvider("p", ProviderRateLimited("429")), FakeProvider("f")
    res = await make_router(p, f, limiter).complete(KEY, REQ)
    assert res.served_by == "fallback" and res.response.text == "from f"


@pytest.mark.parametrize("exc", [ProviderUnavailable("HTTP 503"), ProviderUnavailable("ConnectError")])
async def test_5xx_and_connection_errors_also_fail_over(limiter, exc):
    res = await make_router(FakeProvider("p", exc), FakeProvider("f"), limiter).complete(KEY, REQ)
    assert res.served_by == "fallback"


async def test_timeout_fails_over_and_cancels_the_primary(limiter):
    p, f = FakeProvider("p", slow(1.0)), FakeProvider("f")
    t0 = time.perf_counter()
    res = await make_router(p, f, limiter, timeout=0.1).complete(KEY, REQ)
    elapsed = time.perf_counter() - t0
    assert res.served_by == "fallback" and res.response.text == "from f"
    assert 0.1 <= elapsed < 0.5  # waited out the timeout, then went straight to the fallback
    assert p.cancelled == 1 and p.completed == 0  # the slow call was cancelled, not abandoned


async def test_late_primary_answer_is_never_used(limiter):
    """Race: primary would finish *just after* the deadline. Fallback must win, deterministically."""
    p, f = FakeProvider("p", slow(0.12, "primary-late")), FakeProvider("f")
    r = make_router(p, f, limiter, timeout=0.1)
    for _ in range(5):
        res = await r.complete(KEY, REQ)
        assert res.response.text == "from f"
    await asyncio.sleep(0.3)  # let any stray primary task finish; it must not have produced output
    assert p.completed == 0


async def test_primary_finishing_just_before_deadline_wins(limiter):
    p, f = FakeProvider("p", slow(0.03, "primary-ok")), FakeProvider("f")
    res = await make_router(p, f, limiter, timeout=0.3).complete(KEY, REQ)
    assert res.response.text == "primary-ok" and f.calls == 0


async def test_rejected_request_is_not_retried_on_the_fallback(limiter):
    p, f = FakeProvider("p", ProviderRejected("HTTP 400: bad param")), FakeProvider("f")
    with pytest.raises(GatewayError) as e:
        await make_router(p, f, limiter).complete(KEY, REQ)
    assert e.value.status == 400 and f.calls == 0


# ---------------------------------------------------------------- total failure -> sanitized errors


@pytest.mark.parametrize(
    "fallback_behavior, status, type_",
    [
        (ProviderUnavailable("HTTP 500 Traceback (most recent call last): File '/srv/app.py'"), 502, "upstream_unavailable"),
        (ProviderRateLimited("429"), 503, "upstream_unavailable"),
        (slow(5.0), 504, "upstream_timeout"),
        (RuntimeError("boom at /srv/internal/secret.py:42"), 500, "internal_error"),
    ],
)
async def test_both_providers_failing_returns_standardized_error(limiter, fallback_behavior, status, type_):
    r = ModelRouter(
        FakeProvider("p", ProviderRateLimited("429 from api.vendor.internal")),
        FakeProvider("f", fallback_behavior),
        limiter,
        primary_timeout_s=0.1,
        fallback_timeout_s=0.2,
    )
    with pytest.raises(GatewayError) as e:
        await r.complete(KEY, REQ, request_id="req-1")
    assert (e.value.status, e.value.type) == (status, type_)
    body = str(e.value.payload("req-1"))
    for leak in ("Traceback", "/srv", "secret", "vendor.internal", "boom", "429 from"):
        assert leak not in body


async def test_unexpected_primary_exception_is_sanitized_not_failed_over(limiter):
    p, f = FakeProvider("p", ValueError("db password=hunter2")), FakeProvider("f")
    with pytest.raises(GatewayError) as e:
        await make_router(p, f, limiter).complete(KEY, REQ)
    assert e.value.status == 500 and "hunter2" not in str(e.value.payload("x"))


async def test_failures_are_logged_server_side_with_request_id(limiter, caplog):
    caplog.set_level(logging.WARNING, logger="llm-router")
    p = FakeProvider("p", ProviderUnavailable("upstream said: kaboom"))
    f = FakeProvider("f", ProviderUnavailable("also down"))
    with pytest.raises(GatewayError):
        await make_router(p, f, limiter).complete(KEY, REQ, request_id="rid-77")
    assert "rid-77" in caplog.text and "kaboom" in caplog.text  # detail lives in logs only


# ---------------------------------------------------------------- rate limiting integration


async def test_rate_limited_request_never_reaches_a_provider(limiter):
    p, f = FakeProvider("p"), FakeProvider("f")
    r = make_router(p, f, limiter)
    await limiter.reserve(KEY, 50_000)
    with pytest.raises(GatewayError) as e:
        await r.complete(KEY, REQ)
    assert e.value.status == 429 and e.value.type == "rate_limit_exceeded"
    assert e.value.retry_after_s and 1 <= e.value.retry_after_s <= 60
    assert (p.calls, f.calls) == (0, 0)


async def test_oversized_request_gets_413(limiter):
    huge = CompletionRequest(prompt="x" * 10, max_tokens=60_000)
    with pytest.raises(GatewayError) as e:
        await make_router(FakeProvider("p"), FakeProvider("f"), limiter).complete(KEY, huge)
    assert e.value.status == 413


async def test_failover_charges_tokens_once(limiter):
    p, f = FakeProvider("p", ProviderRateLimited("x")), FakeProvider("f")
    await make_router(p, f, limiter).complete(KEY, REQ)
    assert await limiter.usage(KEY) == 100  # provider-reported usage, charged once


async def test_estimate_is_replaced_by_reported_usage(limiter):
    assert REQ.estimated_tokens() > 100
    await make_router(FakeProvider("p"), FakeProvider("f"), limiter).complete(KEY, REQ)
    assert await limiter.usage(KEY) == 100


async def test_estimate_is_kept_when_provider_reports_no_usage(limiter):
    p = FakeProvider("p", CompletionResponse(text="hi", total_tokens=None))
    await make_router(p, FakeProvider("f"), limiter).complete(KEY, REQ)
    assert await limiter.usage(KEY) == REQ.estimated_tokens()


async def test_total_failure_refunds_the_reservation(limiter):
    r = make_router(FakeProvider("p", ProviderUnavailable("x")), FakeProvider("f", ProviderUnavailable("y")), limiter)
    with pytest.raises(GatewayError):
        await r.complete(KEY, REQ)
    assert await limiter.usage(KEY) == 0


async def test_cancelled_request_refunds_the_reservation(limiter):
    r = make_router(FakeProvider("p", slow(5)), FakeProvider("f"), limiter, timeout=10)
    task = asyncio.create_task(r.complete(KEY, REQ))
    await asyncio.sleep(0.05)
    assert await limiter.usage(KEY) > 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await limiter.usage(KEY) == 0


async def test_concurrent_requests_respect_the_budget_and_failover_independently(limiter):
    calls = {"n": 0}

    async def flaky(_):
        calls["n"] += 1
        if calls["n"] % 2:
            raise ProviderRateLimited("429")
        return CompletionResponse(text="p-ok", total_tokens=1_000)

    r = make_router(FakeProvider("p", flaky), FakeProvider("f", CompletionResponse(text="f-ok", total_tokens=1_000)), limiter)
    big = CompletionRequest(prompt="x", max_tokens=1_000)  # estimate ~1001
    results = await asyncio.gather(*[r.complete(KEY, big) for _ in range(80)], return_exceptions=True)
    ok = [x for x in results if not isinstance(x, Exception)]
    denied = [x for x in results if isinstance(x, GatewayError) and x.status == 429]
    assert len(ok) + len(denied) == 80 and len(ok) <= 50
    assert await limiter.usage(KEY) <= 50_000 + 1_000 * 2  # reservations are atomic; only adjust() can overshoot slightly
    assert {x.served_by for x in ok} == {"primary", "fallback"}


# ---------------------------------------------------------------- HttpProvider mapping


@pytest.mark.parametrize(
    "status, exc_type",
    [(429, ProviderRateLimited), (500, ProviderUnavailable), (503, ProviderUnavailable), (400, ProviderRejected), (422, ProviderRejected)],
)
async def test_http_provider_maps_status_codes(status, exc_type):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(status, text="body")))
    with pytest.raises(exc_type):
        await HttpProvider("p", "http://x/v1/completions", client=client).complete(REQ)


async def test_http_provider_maps_network_errors_to_unavailable():
    def boom(req):
        raise httpx.ConnectError("refused")

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    with pytest.raises(ProviderUnavailable):
        await HttpProvider("p", "http://x", client=client).complete(REQ)


async def test_http_provider_parses_success():
    payload = {"choices": [{"text": "hi"}], "usage": {"total_tokens": 7}}
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload)))
    res = await HttpProvider("p", "http://x", client=client).complete(REQ)
    assert (res.text, res.total_tokens) == ("hi", 7)


# ---------------------------------------------------------------- HTTP API


@pytest.fixture
async def api(tmp_path):
    state = {}

    def build(primary, fallback, timeout=0.1):
        lim = SlidingWindowLimiter(str(tmp_path / "api.sqlite3"))
        state["app"] = app_module.create_app(primary, fallback, limiter=lim, primary_timeout_s=timeout)
        return state["app"]

    clients = []

    async def client_for(primary, fallback, **kw):
        app = build(primary, fallback, **kw)
        ctx = app.router.lifespan_context(app)
        await ctx.__aenter__()
        c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")
        clients.append((c, ctx))
        return c

    yield client_for
    for c, ctx in clients:
        await c.aclose()
        await ctx.__aexit__(None, None, None)


def authed(key=KEY):
    return {"Authorization": f"Bearer {key}"}


async def test_api_success_and_served_by_header(api):
    c = await api(FakeProvider("p"), FakeProvider("f"))
    r = await c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 10}, headers=authed())
    assert r.status_code == 200 and r.json()["text"] == "from p"
    assert r.headers["x-gateway-served-by"] == "primary"
    assert int(r.headers["x-ratelimit-remaining-tokens"]) > 0


async def test_api_failover_is_visible_in_header(api):
    c = await api(FakeProvider("p", ProviderRateLimited("x")), FakeProvider("f"))
    r = await c.post("/v1/completions", json={"prompt": "hi"}, headers=authed())
    assert r.status_code == 200 and r.headers["x-gateway-served-by"] == "fallback"


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Basic x"}, {"Authorization": "Bearer "}])
async def test_api_requires_bearer_key(api, headers):
    c = await api(FakeProvider("p"), FakeProvider("f"))
    r = await c.post("/v1/completions", json={"prompt": "hi"}, headers=headers)
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_required"


@pytest.mark.parametrize("body", [{}, {"prompt": ""}, {"prompt": "x", "max_tokens": 0}, {"prompt": 5}, {"prompt": "x", "max_tokens": "many"}])
async def test_api_validates_body(api, body):
    c = await api(FakeProvider("p"), FakeProvider("f"))
    r = await c.post("/v1/completions", json=body, headers=authed())
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request"


async def test_api_rate_limit_returns_429_with_retry_after(api):
    p = FakeProvider("p")
    c = await api(p, FakeProvider("f"))
    ok = await c.post("/v1/completions", json={"prompt": "x", "max_tokens": 49_000}, headers=authed())
    assert ok.status_code == 200
    # the provider reported only 100 tokens, so the budget was refunded down to 100: fill it up again
    p.behavior = CompletionResponse(text="big", total_tokens=49_950)
    await c.post("/v1/completions", json={"prompt": "x", "max_tokens": 10}, headers=authed())
    r = await c.post("/v1/completions", json={"prompt": "x", "max_tokens": 5_000}, headers=authed())
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1
    body = r.json()["error"]
    assert body["type"] == "rate_limit_exceeded" and body["retry_after_seconds"] >= 1
    assert body["request_id"] == r.headers["x-request-id"]


async def test_api_standard_error_shape_on_total_failure_and_no_leaks(api):
    c = await api(
        FakeProvider("p", ProviderUnavailable("Traceback in /srv/x.py")),
        FakeProvider("f", ProviderUnavailable("api.secret-vendor.internal exploded")),
    )
    r = await c.post("/v1/completions", json={"prompt": "hi"}, headers=authed())
    assert r.status_code == 502
    assert set(r.json()["error"]) == {"type", "message", "request_id"}
    assert "Traceback" not in r.text and "secret-vendor" not in r.text and "/srv" not in r.text


async def test_api_unhandled_exception_is_sanitized(api, monkeypatch):
    c = await api(FakeProvider("p"), FakeProvider("f"))

    async def explode(*a, **k):
        raise RuntimeError("sqlite3.OperationalError: /var/db/secret.sqlite3 is locked")

    monkeypatch.setattr(c._transport.app.state.router.limiter, "reserve", explode)
    r = await c.post("/v1/completions", json={"prompt": "hi"}, headers=authed())
    assert r.status_code == 500 and r.json()["error"]["type"] == "internal_error"
    assert "sqlite3" not in r.text and "secret" not in r.text


async def test_api_timeout_failover_end_to_end(api):
    c = await api(FakeProvider("p", slow(2.0)), FakeProvider("f"), timeout=0.1)
    t0 = time.perf_counter()
    r = await c.post("/v1/completions", json={"prompt": "hi"}, headers=authed())
    assert r.status_code == 200 and r.headers["x-gateway-served-by"] == "fallback"
    assert time.perf_counter() - t0 < 1.0
