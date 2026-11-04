"""Mock LLM provider: serves a canned reply as an OpenAI-style SSE stream.

`make_stream_bytes` is also used by the tests with httpx.MockTransport, which (unlike
ASGITransport) delivers the body incrementally, so streaming behaviour is observable.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable


def sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def token_events(pieces: Iterable[str], model: str = "mock-1") -> list[bytes]:
    base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": model}
    events = [sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})]
    events += [sse({**base, "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}) for p in pieces]
    events.append(sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
    events.append(b"data: [DONE]\n\n")
    return events


def split_bytes(data: bytes, size: int) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


async def delayed(chunks: Iterable[bytes], delay: float = 0.0) -> AsyncIterator[bytes]:
    for c in chunks:
        if delay:
            await asyncio.sleep(delay)
        yield c
