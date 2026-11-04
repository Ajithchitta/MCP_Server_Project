import asyncio

import pytest

from limiter import Denied, Reservation, SlidingWindowLimiter

KEY = "sk-tenant-a"


class Clock:
    def __init__(self, t: int = 1_000_000):
        self.t = t

    def __call__(self) -> int:
        return self.t

    def advance(self, ms: int) -> None:
        self.t += ms


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
async def limiter(tmp_path, clock):
    lim = SlidingWindowLimiter(str(tmp_path / "limits.sqlite3"), limit=50_000, window_ms=60_000, now_ms=clock)
    await lim.open()
    yield lim
    await lim.close()


# ---------------------------------------------------------------- admission


async def test_admits_up_to_exactly_the_limit_then_denies(limiter):
    r = await limiter.reserve(KEY, 30_000)
    assert isinstance(r, Reservation) and r.remaining == 20_000
    r = await limiter.reserve(KEY, 20_000)
    assert isinstance(r, Reservation) and r.remaining == 0
    d = await limiter.reserve(KEY, 1)
    assert isinstance(d, Denied) and d.used == 50_000


async def test_request_larger_than_the_whole_limit_can_never_fit(limiter):
    d = await limiter.reserve(KEY, 50_001)
    assert isinstance(d, Denied) and d.too_large and d.retry_after_ms is None


async def test_denied_request_is_not_charged(limiter):
    await limiter.reserve(KEY, 49_000)
    await limiter.reserve(KEY, 5_000)  # denied
    assert await limiter.usage(KEY) == 49_000


async def test_tenants_are_isolated(limiter):
    await limiter.reserve("tenant-a", 50_000)
    assert isinstance(await limiter.reserve("tenant-a", 1), Denied)
    assert isinstance(await limiter.reserve("tenant-b", 50_000), Reservation)


async def test_zero_token_request_is_admitted_even_when_full(limiter):
    await limiter.reserve(KEY, 50_000)
    assert isinstance(await limiter.reserve(KEY, 0), Reservation)


# ---------------------------------------------------------------- sliding window + eviction


async def test_old_usage_slides_out_of_the_window(limiter, clock):
    await limiter.reserve(KEY, 50_000)
    clock.advance(59_999)
    assert isinstance(await limiter.reserve(KEY, 1), Denied)  # still inside the window
    clock.advance(1)  # now exactly one window old => expired
    assert isinstance(await limiter.reserve(KEY, 50_000), Reservation)


async def test_window_is_sliding_not_fixed(limiter, clock):
    """Usage expires piecemeal as each entry ages out, not all at once at a boundary."""
    await limiter.reserve(KEY, 20_000)  # t=0
    clock.advance(30_000)
    await limiter.reserve(KEY, 30_000)  # t=30s  -> full
    assert isinstance(await limiter.reserve(KEY, 10_000), Denied)
    clock.advance(30_000)  # t=60s: the first 20k expired, the 30k has not
    assert await limiter.usage(KEY) == 30_000
    assert isinstance(await limiter.reserve(KEY, 20_000), Reservation)
    assert isinstance(await limiter.reserve(KEY, 1), Denied)


async def test_expired_rows_are_physically_evicted(limiter, clock):
    for _ in range(20):
        await limiter.reserve(KEY, 10)
    assert await limiter.row_count() == 20
    clock.advance(60_000)
    await limiter.reserve("someone-else", 1)  # any reservation triggers eviction
    assert await limiter.row_count() == 1


async def test_retry_after_points_at_the_moment_enough_tokens_free_up(limiter, clock):
    await limiter.reserve(KEY, 10_000)  # t=0
    clock.advance(10_000)
    await limiter.reserve(KEY, 40_000)  # t=10s, now full
    d = await limiter.reserve(KEY, 5_000)
    # needs 5k freed -> the 10k entry from t=0 expires at t=60s; we are at t=10s
    assert isinstance(d, Denied) and 49_000 <= d.retry_after_ms <= 51_000
    clock.advance(d.retry_after_ms)
    assert isinstance(await limiter.reserve(KEY, 5_000), Reservation)


async def test_retry_after_is_exact_and_never_exceeds_the_window(limiter, clock):
    await limiter.reserve(KEY, 50_000)
    d = await limiter.reserve(KEY, 1)
    assert d.retry_after_ms == 60_000  # not 60_001: an entry is expired at exactly ts + window
    clock.advance(d.retry_after_ms - 1)
    assert isinstance(await limiter.reserve(KEY, 1), Denied)
    clock.advance(1)
    assert isinstance(await limiter.reserve(KEY, 1), Reservation)


async def test_retry_after_waits_for_multiple_entries_when_needed(limiter, clock):
    await limiter.reserve(KEY, 10_000)  # t=0
    clock.advance(20_000)
    await limiter.reserve(KEY, 10_000)  # t=20s
    clock.advance(20_000)
    await limiter.reserve(KEY, 30_000)  # t=40s -> full (50k)
    d = await limiter.reserve(KEY, 15_000)  # must free 15k => needs both early entries gone => t=80s
    assert isinstance(d, Denied) and 39_000 <= d.retry_after_ms <= 41_000


# ---------------------------------------------------------------- two-phase accounting


async def test_adjust_replaces_estimate_with_actual_usage(limiter):
    r = await limiter.reserve(KEY, 10_000)
    await limiter.adjust(r.id, 1_200)
    assert await limiter.usage(KEY) == 1_200


async def test_adjust_upward_is_recorded_even_past_the_limit(limiter):
    r = await limiter.reserve(KEY, 40_000)
    await limiter.adjust(r.id, 55_000)  # provider used more than estimated
    assert await limiter.usage(KEY) == 55_000
    assert isinstance(await limiter.reserve(KEY, 1), Denied)


async def test_release_refunds_the_reservation(limiter):
    r = await limiter.reserve(KEY, 50_000)
    await limiter.release(r.id)
    assert await limiter.usage(KEY) == 0
    assert isinstance(await limiter.reserve(KEY, 50_000), Reservation)


# ---------------------------------------------------------------- concurrency


async def test_concurrent_reservations_never_exceed_the_limit(limiter):
    results = await asyncio.gather(*[limiter.reserve(KEY, 1_000) for _ in range(200)])
    admitted = [r for r in results if isinstance(r, Reservation)]
    assert len(admitted) == 50  # exactly limit / cost, no check-then-act race
    assert await limiter.usage(KEY) == 50_000


async def test_two_connections_to_the_same_file_share_one_budget(tmp_path, clock):
    path = str(tmp_path / "shared.sqlite3")
    a = SlidingWindowLimiter(path, now_ms=clock)
    b = SlidingWindowLimiter(path, now_ms=clock)
    await a.open()
    await b.open()
    try:
        results = await asyncio.gather(*[(a if i % 2 else b).reserve(KEY, 1_000) for i in range(120)])
        assert sum(isinstance(r, Reservation) for r in results) == 50
    finally:
        await a.close()
        await b.close()


# ---------------------------------------------------------------- persistence & hygiene


async def test_state_survives_restart_because_it_is_on_disk(tmp_path, clock):
    path = str(tmp_path / "persist.sqlite3")
    async with SlidingWindowLimiter(path, now_ms=clock) as lim:
        await lim.reserve(KEY, 45_000)
    async with SlidingWindowLimiter(path, now_ms=clock) as lim:
        assert await lim.usage(KEY) == 45_000
        assert isinstance(await lim.reserve(KEY, 10_000), Denied)


async def test_api_keys_are_not_stored_in_clear_text(tmp_path, clock):
    path = tmp_path / "secrets.sqlite3"
    async with SlidingWindowLimiter(str(path), now_ms=clock) as lim:
        await lim.reserve("sk-super-secret-key", 10)
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert b"sk-super-secret-key" not in raw


async def test_negative_tokens_rejected(limiter):
    with pytest.raises(ValueError):
        await limiter.reserve(KEY, -1)


async def test_use_before_open_is_a_clear_error(tmp_path):
    lim = SlidingWindowLimiter(str(tmp_path / "x.sqlite3"))
    with pytest.raises(RuntimeError):
        await lim.reserve(KEY, 1)
