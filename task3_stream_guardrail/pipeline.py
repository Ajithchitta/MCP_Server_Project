"""SSE stream transformer: upstream bytes in -> redacted SSE bytes out, chunk by chunk.

Handles OpenAI-style streams (`data: {"choices":[{"index":0,"delta":{"content":"..."}}]}`
terminated by `data: [DONE]`) and legacy completions (`choices[].text`).

Nothing here accumulates the response: the SSE framer holds at most one partial event and
each choice's StreamRedactor holds a bounded tail.
"""

from __future__ import annotations

import codecs
import copy
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from redactor import StreamRedactor

log = logging.getLogger("llm-gateway.pipeline")


class SSEFramer:
    """Incrementally split a byte stream into SSE events (blank-line separated)."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""

    def feed(self, data: bytes) -> list[str]:
        # An incremental decoder keeps multi-byte characters split across TCP chunks intact.
        self._buf += self._decoder.decode(data).replace("\r\n", "\n")
        *events, self._buf = self._buf.split("\n\n")
        return [e for e in events if e.strip()]

    def finish(self) -> list[str]:
        self._buf += self._decoder.decode(b"", final=True)
        rest, self._buf = self._buf, ""
        return [rest] if rest.strip() else []


def _data_of(event: str) -> str | None:
    lines = [ln[5:].lstrip(" ") if ln.startswith("data:") else None for ln in event.split("\n")]
    parts = [ln for ln in lines if ln is not None]
    return "\n".join(parts) if parts else None


def _encode(obj: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(obj, separators=(',', ':'), ensure_ascii=False)}\n\n".encode()


def _text_field(choice: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """Return (container, key) holding the text of a choice, if any."""
    delta = choice.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return delta, "content"
    if isinstance(choice.get("text"), str):
        return choice, "text"
    return None


def _flush_event(template: dict[str, Any], index: int, text: str, legacy: bool) -> bytes:
    ev = copy.deepcopy(template)
    ev.pop("usage", None)
    choice: dict[str, Any] = {"index": index, "finish_reason": None}
    if legacy:
        choice["text"] = text
    else:
        choice["delta"] = {"content": text}
    ev["choices"] = [choice]
    return _encode(ev)


async def redact_event_stream(
    upstream: AsyncIterator[bytes],
    *,
    redactor_factory=StreamRedactor,
) -> AsyncIterator[bytes]:
    framer = SSEFramer()
    redactors: dict[int, StreamRedactor] = {}
    template: dict[str, Any] | None = None
    legacy = False
    done_sent = False

    def redactor_for(idx: int) -> StreamRedactor:
        if idx not in redactors:
            redactors[idx] = redactor_factory()
        return redactors[idx]

    def flush_all() -> list[bytes]:
        out = []
        for idx in sorted(redactors):
            tail = redactors[idx].flush()
            if tail and template is not None:
                out.append(_flush_event(template, idx, tail, legacy))
        return out

    def handle(event: str) -> list[bytes]:
        nonlocal template, legacy, done_sent
        data = _data_of(event)
        raw = (event + "\n\n").encode()
        if data is None:
            return [raw]  # comment / keep-alive lines pass straight through
        if data.strip() == "[DONE]":
            done_sent = True
            return [*flush_all(), raw]
        try:
            obj = json.loads(data)
        except ValueError:
            return [raw]
        if not isinstance(obj, dict) or not isinstance(obj.get("choices"), list):
            return [raw]

        template = {k: v for k, v in obj.items() if k != "choices"}
        out: list[bytes] = []
        had_text = False
        any_text_left = False
        has_other_signal = False

        for choice in obj["choices"]:
            if not isinstance(choice, dict):
                continue
            idx = choice.get("index", 0) if isinstance(choice.get("index", 0), int) else 0
            field = _text_field(choice)
            finished = choice.get("finish_reason") is not None
            released = ""
            if field is not None:
                container, key = field
                legacy = key == "text"
                had_text = True
                released = redactor_for(idx).feed(container[key])
                if set(container) - {key, "index", "logprobs", "finish_reason"} and container is not choice:
                    has_other_signal = True  # e.g. a role or tool_calls alongside content
            else:
                has_other_signal = True
            if finished:
                has_other_signal = True
                # The choice is over: nothing more will arrive, so release its held tail now.
                tail = redactor_for(idx).flush()
                if field is not None:
                    released += tail  # same event, so ordering is preserved
                elif tail:
                    out.append(_flush_event(template, idx, tail, legacy))  # precedes the finish event
            if field is not None:
                container[key] = released
                any_text_left = any_text_left or bool(released)

        if had_text and not any_text_left and not has_other_signal:
            return out  # everything in this event is still held back; nothing to send yet
        out.append(_encode(obj))
        return out

    async for chunk in upstream:
        for event in framer.feed(chunk):
            for piece in handle(event):
                yield piece
    for event in framer.finish():
        for piece in handle(event):
            yield piece
    if not done_sent:
        # Upstream ended without [DONE] (or failed): never strand held text.
        for piece in flush_all():
            yield piece
