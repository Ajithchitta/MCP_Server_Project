"""Token-aware sliding-window rate limiter backed by an on-disk SQLite file.

Algorithm: an exact sliding *log*. Every admitted request writes one row (key, timestamp,
tokens). A request is admitted iff   sum(tokens of rows newer than now - window) + cost <= limit.
Rows at or past the window edge are evicted on every reservation, so the table only ever
holds roughly one window of traffic.

Correctness under concurrency
  * check + insert happen inside one `BEGIN IMMEDIATE` transaction, so two concurrent
    requests can never both squeeze under the limit (no check-then-act race), including across
    processes sharing the file (WAL + busy_timeout).
  * a single connection is shared, so an asyncio.Lock keeps coroutines from interleaving
    statements inside each other's transactions.

Two-phase accounting: `reserve()` charges an estimate up-front; `adjust()` replaces it with the
real usage once the provider answers; `release()` refunds it if the request never produced output.

API keys are stored only as SHA-256 digests, never in clear text.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass

import aiosqlite

DEFAULT_LIMIT = 50_000
DEFAULT_WINDOW_MS = 60_000


def _wall_clock_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Reservation:
    id: int
    tokens: int
    remaining: int  # tokens left in the window after this reservation


@dataclass(frozen=True)
class Denied:
    retry_after_ms: int | None  # None => the request can never fit (cost > limit)
    used: int
    limit: int

    @property
    def too_large(self) -> bool:
        return self.retry_after_ms is None


class SlidingWindowLimiter:
    def __init__(
        self,
        path: str,
        *,
        limit: int = DEFAULT_LIMIT,
        window_ms: int = DEFAULT_WINDOW_MS,
        now_ms=_wall_clock_ms,
    ) -> None:
        self._path = path
        self.limit = limit
        self.window_ms = window_ms
        self._now_ms = now_ms
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ lifecycle

    async def open(self) -> None:
        # isolation_level=None => autocommit; we issue BEGIN/COMMIT ourselves.
        self._db = await aiosqlite.connect(self._path, isolation_level=None)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.execute("PRAGMA busy_timeout=5000")
        await self._db.execute(
            """CREATE TABLE IF NOT EXISTS usage (
                   id       INTEGER PRIMARY KEY AUTOINCREMENT,
                   key_hash TEXT    NOT NULL,
                   ts_ms    INTEGER NOT NULL,
                   tokens   INTEGER NOT NULL CHECK (tokens >= 0)
               )"""
        )
        await self._db.execute("CREATE INDEX IF NOT EXISTS usage_key_ts ON usage (key_hash, ts_ms)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS usage_ts ON usage (ts_ms)")

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def __aenter__(self) -> "SlidingWindowLimiter":
        await self.open()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("limiter is not open")
        return self._db

    @staticmethod
    def hash_key(api_key: str) -> str:
        return hashlib.sha256(api_key.encode()).hexdigest()

    # ------------------------------------------------------------------ operations

    async def reserve(self, api_key: str, tokens: int) -> Reservation | Denied:
        """Atomically evict expired rows, check the budget and charge `tokens`."""
        if tokens < 0:
            raise ValueError("tokens must be >= 0")
        key = self.hash_key(api_key)
        async with self._lock:
            db = self.db
            await db.execute("BEGIN IMMEDIATE")
            try:
                now = self._now_ms()
                cutoff = now - self.window_ms
                # Eviction: rows exactly on the edge are expired, so the window is (now-window, now].
                await db.execute("DELETE FROM usage WHERE ts_ms <= ?", (cutoff,))
                async with db.execute(
                    "SELECT COALESCE(SUM(tokens), 0) FROM usage WHERE key_hash = ?", (key,)
                ) as cur:
                    (used,) = await cur.fetchone()

                if tokens > self.limit:
                    await db.execute("COMMIT")
                    return Denied(retry_after_ms=None, used=used, limit=self.limit)

                if used + tokens > self.limit:
                    retry = await self._retry_after(key, used + tokens - self.limit, now)
                    await db.execute("COMMIT")
                    return Denied(retry_after_ms=retry, used=used, limit=self.limit)

                cur = await db.execute(
                    "INSERT INTO usage (key_hash, ts_ms, tokens) VALUES (?, ?, ?)", (key, now, tokens)
                )
                rid = cur.lastrowid
                await db.execute("COMMIT")
                return Reservation(id=rid, tokens=tokens, remaining=self.limit - used - tokens)
            except BaseException:
                await self._rollback()
                raise

    async def _retry_after(self, key: str, must_free: int, now: int) -> int:
        """Milliseconds until enough old rows expire to free `must_free` tokens."""
        freed = 0
        async with self.db.execute(
            "SELECT ts_ms, tokens FROM usage WHERE key_hash = ? ORDER BY ts_ms ASC, id ASC", (key,)
        ) as cur:
            async for ts, tok in cur:
                freed += tok
                if freed >= must_free:
                    # A row is expired once now >= ts + window (eviction uses ts <= now - window),
                    # so this is the exact first moment the request would fit.
                    return max(1, ts + self.window_ms - now)
        return self.window_ms  # unreachable when must_free <= used; defensive

    async def adjust(self, reservation_id: int, actual_tokens: int) -> None:
        """Replace the up-front estimate with the provider-reported usage."""
        async with self._lock:
            await self.db.execute("UPDATE usage SET tokens = ? WHERE id = ?", (max(0, actual_tokens), reservation_id))

    async def release(self, reservation_id: int) -> None:
        """Refund a reservation (the request produced nothing)."""
        async with self._lock:
            await self.db.execute("DELETE FROM usage WHERE id = ?", (reservation_id,))

    async def usage(self, api_key: str) -> int:
        key = self.hash_key(api_key)
        cutoff = self._now_ms() - self.window_ms
        async with self._lock:
            async with self.db.execute(
                "SELECT COALESCE(SUM(tokens), 0) FROM usage WHERE key_hash = ? AND ts_ms > ?", (key, cutoff)
            ) as cur:
                (used,) = await cur.fetchone()
        return used

    async def row_count(self) -> int:
        async with self._lock:
            async with self.db.execute("SELECT COUNT(*) FROM usage") as cur:
                (n,) = await cur.fetchone()
        return n

    async def _rollback(self) -> None:
        try:
            await self.db.execute("ROLLBACK")
        except Exception:  # pragma: no cover - nothing to roll back
            pass
