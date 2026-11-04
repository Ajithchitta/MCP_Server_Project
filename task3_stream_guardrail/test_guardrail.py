import asyncio
import json
import random
import time
import tracemalloc

import httpx
import pytest

import gateway
from mock_provider import delayed, split_bytes, token_events
from pipeline import SSEFramer, redact_event_stream
from redactor import StreamRedactor

R = "[REDACTED]"


def redact_chunks(chunks):
    r = StreamRedactor()
    out = [r.feed(c) for c in chunks]
    out.append(r.flush())
    return "".join(out), r


def redact_once(text):
    return redact_chunks([text])[0]


# ------------------------------------------------------------------ redactor: patterns


@pytest.mark.parametrize(
    "text, expected",
    [
        ("mail john.doe+tag@example.co.uk now", f"mail {R} now"),
        ("ssn 123-45-6789.", f"ssn {R}."),
        ("card 4111 1111 1111 1111 ok", f"card {R} ok"),
        ("card 4111-1111-1111-1111 ok", f"card {R} ok"),
        ("card 4111111111111111", f"card {R}"),
        ("amex 378282246310005!", f"amex {R}!"),
        ("a@b.co and c@d.org", f"{R} and {R}"),
        ("end with a@b.com.", f"end with {R}."),
    ],
)
def test_patterns_redacted(text, expected):
    assert redact_once(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "order 12345 shipped",
        "phone 555-1234",
        "version 1.2.3 and @handle",
        "not an ssn 1234-56-7890",
        "luhn-invalid 1234 5678 9012 3456",
        "email-ish user@localhost",
        "plain prose, nothing to see.",
    ],
)
def test_non_pii_untouched(text):
    assert redact_once(text) == text


def test_card_embedded_in_longer_digit_run():
    assert redact_once("4111 1111 1111 1111 9 apples") == f"{R} 9 apples"


def test_two_cards_back_to_back():
    assert redact_once("4111 1111 1111 1111 5500 0000 0000 0004") == f"{R} {R}"


# ------------------------------------------------------------------ redactor: streaming correctness

SAMPLE = (
    "Hi! Contact john.doe@example.com or jane@corp.io. My SSN is 123-45-6789 and "
    "my card is 4111 1111 1111 1111 (exp 12/29). Order 55501 ships today. Bye a@b.co"
)


def test_split_at_every_single_position_matches_one_shot():
    expected = redact_once(SAMPLE)
    for cut in range(1, len(SAMPLE)):
        got, _ = redact_chunks([SAMPLE[:cut], SAMPLE[cut:]])
        assert got == expected, f"cut at {cut}"
    assert R in expected and "example.com" not in expected and "6789" not in expected


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13])
def test_fixed_chunk_sizes_match_one_shot(size):
    chunks = [SAMPLE[i : i + size] for i in range(0, len(SAMPLE), size)]
    assert redact_chunks(chunks)[0] == redact_once(SAMPLE)


def test_random_chunking_matches_one_shot():
    rng = random.Random(1234)
    expected = redact_once(SAMPLE)
    for _ in range(300):
        chunks, i = [], 0
        while i < len(SAMPLE):
            n = rng.randint(1, 12)
            chunks.append(SAMPLE[i : i + n])
            i += n
        assert redact_chunks(chunks)[0] == expected


def test_email_split_across_three_chunks_never_leaks_a_fragment():
    r = StreamRedactor()
    emitted = r.feed("write to john") + r.feed("@exam") + r.feed("ple.com please") + r.flush()
    assert emitted == f"write to {R} please"


def test_nothing_is_released_that_could_still_become_pii():
    r = StreamRedactor()
    assert r.feed("see john") == "see "  # "john" may still grow into an email
    assert r.feed("@ex.com") == ""  # complete, but may still extend (".uk"), so still held
    assert r.feed(" ok") == f"{R} "  # the trailing word "ok" is held in turn
    assert r.flush() == "ok"


def test_text_is_released_promptly_when_it_cannot_be_pii():
    r = StreamRedactor()
    assert r.feed("The quick brown ") == "The quick brown "


def test_pending_buffer_is_bounded_on_adversarial_input():
    r = StreamRedactor()
    for _ in range(2000):
        r.feed("a" * 500)  # one endless "word": could be an email local part forever
        r.feed("1 " * 100)  # endless digit/space run
    assert r.max_pending <= 320 + 320 + 40  # email cap + at most one straddling match
    assert r.pending <= 700


def test_memory_stays_flat_over_a_large_stream():
    r = StreamRedactor()
    chunk = "lorem ipsum dolor sit amet, user@example.com 123-45-6789 " * 4
    tracemalloc.start()
    sink = 0
    for _ in range(50_000):  # ~11 MB of text
        sink += len(r.feed(chunk))
    sink += len(r.flush())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert sink > 0
    assert peak < 200_000, f"peak {peak} bytes: memory grows with stream length"


# ------------------------------------------------------------------ SSE framing


def test_framer_reassembles_events_split_mid_line_and_mid_utf8():
    framer = SSEFramer()
    raw = 'data: {"a":"héllo"}\n\ndata: {"b":2}\n\n'.encode()
    events = []
    for i in range(len(raw)):  # one byte at a time, splitting the 2-byte "é"
        events += framer.feed(raw[i : i + 1])
    assert events == ['data: {"a":"héllo"}', 'data: {"b":2}']


def test_framer_handles_crlf():
    assert SSEFramer().feed(b"data: x\r\n\r\ndata: y\r\n\r\n") == ["data: x", "data: y"]


# ------------------------------------------------------------------ pipeline


async def run_pipeline(chunks, delay=0.0):
    out = b""
    async for piece in redact_event_stream(delayed(chunks, delay)):
        out += piece
    return out.decode()


def parse_stream(text: str):
    """-> (concatenated content, list of raw `data:` payloads)"""
    payloads = [e[6:] for e in text.split("\n\n") if e.startswith("data: ")]
    content = ""
    for p in payloads:
        if p == "[DONE]":
            continue
        for ch in json.loads(p)["choices"]:
            content += (ch.get("delta") or {}).get("content", "") or ch.get("text", "") or ""
    return content, payloads


PIECES = ["Reach me at jo", "hn.doe@exa", "mple.com or call. SSN 123-", "45-67", "89. Done", "."]


@pytest.mark.parametrize("size", [1, 7, 64, 100_000])
async def test_pipeline_redacts_pii_split_across_deltas_and_arbitrary_byte_boundaries(size):
    wire = b"".join(token_events(PIECES))
    out = await run_pipeline(split_bytes(wire, size))
    content, payloads = parse_stream(out)
    assert content == f"Reach me at {R} or call. SSN {R}. Done."
    assert payloads[-1] == "[DONE]"
    assert "example" not in out and "6789" not in out


async def test_pipeline_preserves_structure_role_and_finish_reason():
    out = await run_pipeline([b"".join(token_events(["hello ", "world"]))])
    _, payloads = parse_stream(out)
    objs = [json.loads(p) for p in payloads if p != "[DONE]"]
    assert objs[0]["choices"][0]["delta"].get("role") == "assistant"
    assert objs[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(o["model"] == "mock-1" for o in objs)


async def test_held_tail_is_released_before_the_finish_event():
    out = await run_pipeline([b"".join(token_events(["bye now, mail a@b.co"]))])
    _, payloads = parse_stream(out)
    objs = [json.loads(p) for p in payloads if p != "[DONE]"]
    texts = [(o["choices"][0].get("delta") or {}).get("content") for o in objs]
    last_text_idx = max(i for i, t in enumerate(texts) if t)
    assert objs[last_text_idx]["choices"][0]["delta"]["content"].endswith(R)
    assert last_text_idx < len(objs) - 1 and objs[-1]["choices"][0]["finish_reason"] == "stop"


async def test_truncated_stream_without_done_still_flushes_and_redacts():
    events = token_events(["leak? john@example.com"])[:-2]  # drop finish + [DONE]
    out = await run_pipeline([b"".join(events)])
    content, _ = parse_stream(out)
    assert content == f"leak? {R}"


async def test_multiple_choices_are_redacted_independently():
    base = {"id": "x", "object": "chat.completion.chunk"}

    def ev(idx, text):
        return f"data: {json.dumps({**base, 'choices': [{'index': idx, 'delta': {'content': text}}]})}\n\n".encode()

    wire = ev(0, "a john") + ev(1, "b 123-") + ev(0, "@ex.com z") + ev(1, "45-6789 y") + b"data: [DONE]\n\n"
    out = await run_pipeline([wire])
    by_idx = {0: "", 1: ""}
    for p in [e[6:] for e in out.split("\n\n") if e.startswith("data: {")]:
        for ch in json.loads(p)["choices"]:
            by_idx[ch["index"]] += ch["delta"]["content"]
    assert by_idx == {0: f"a {R} z", 1: f"b {R} y"}


async def test_legacy_completions_text_field_is_redacted():
    ev = lambda t: f'data: {json.dumps({"choices": [{"index": 0, "text": t}]})}\n\n'.encode()
    out = await run_pipeline([ev("mail a@b.com"), ev(" now"), b"data: [DONE]\n\n"])
    content, _ = parse_stream(out)
    assert content == f"mail {R} now"


async def test_comments_and_non_json_events_pass_through():
    out = await run_pipeline([b": keep-alive\n\n", b"data: not-json\n\n", b"data: [DONE]\n\n"])
    assert ": keep-alive" in out and "data: not-json" in out


async def test_first_token_arrives_before_upstream_finishes_ttft():
    events = token_events(["Hello ", "there, ", "friend. ", "More ", "text ", "here."])
    seen_first = None
    t0 = time.perf_counter()
    async for _ in redact_event_stream(delayed(events, delay=0.05)):
        seen_first = time.perf_counter() - t0
        break
    total_upstream = 0.05 * len(events)
    assert seen_first is not None and seen_first < total_upstream / 2, "stream is being buffered"


async def test_stream_is_incremental_not_accumulated():
    """Output is yielded while upstream is still mid-stream (checked with explicit sync points)."""
    gate = asyncio.Event()
    events = token_events(["Hello world. ", "Second sentence. ", "Third."])

    async def upstream():
        for e in events[:3]:
            yield e
        await gate.wait()  # upstream is "still generating"
        for e in events[3:]:
            yield e

    got = []

    async def consume():
        async for piece in redact_event_stream(upstream()):
            got.append(piece)

    task = asyncio.create_task(consume())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if got:
            break
    assert got, "nothing was emitted while upstream was still open"
    assert not task.done()
    gate.set()
    await task


# ------------------------------------------------------------------ gateway endpoint


def mock_upstream(events=None, status=200, chunk=17, exc=None):
    wire = b"".join(events or token_events(PIECES))

    def handler(request: httpx.Request) -> httpx.Response:
        if exc:
            raise exc
        handler.last_body = json.loads(request.content)
        handler.last_headers = request.headers
        if status != 200:
            return httpx.Response(status, text="Traceback: secret internal stack")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(split_bytes(wire, chunk)))

    return handler


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for c in self.chunks:
            yield c


def make_client(handler, **kw):
    up = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = gateway.create_app("http://provider/v1/chat/completions", client=up, **kw)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")


async def test_endpoint_streams_redacted_sse():
    h = mock_upstream()
    async with make_client(h, api_key="sk-upstream") as c:
        r = await c.post("/v1/chat/completions", json={"model": "m", "messages": [], "stream": False})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    content, payloads = parse_stream(r.text)
    assert content == f"Reach me at {R} or call. SSN {R}. Done."
    assert h.last_body["stream"] is True  # forced upstream
    assert h.last_headers["authorization"] == "Bearer sk-upstream"


@pytest.mark.parametrize("bad", [b"{nope", b"[1,2]"])
async def test_endpoint_rejects_bad_bodies(bad):
    async with make_client(mock_upstream()) as c:
        r = await c.post("/v1/chat/completions", content=bad, headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request"


@pytest.mark.parametrize("status, expected", [(429, 429), (500, 502), (401, 502)])
async def test_upstream_errors_are_sanitized(status, expected):
    async with make_client(mock_upstream(status=status)) as c:
        r = await c.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code == expected
    assert "Traceback" not in r.text and "secret" not in r.text


async def test_upstream_connection_failure_is_sanitized():
    h = mock_upstream(exc=httpx.ConnectError("provider.internal:443 refused"))
    async with make_client(h) as c:
        r = await c.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code == 502 and "internal" not in r.text


async def test_mid_stream_failure_ends_with_sanitized_error_event():
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield token_events(["partial text "])[1]
            raise httpx.ReadError("socket secret-host reset")

    def handler(request):
        return httpx.Response(200, stream=Broken())

    async with make_client(handler) as c:
        r = await c.post("/v1/chat/completions", json={"messages": []})
    assert "Stream interrupted" in r.text and "secret-host" not in r.text
