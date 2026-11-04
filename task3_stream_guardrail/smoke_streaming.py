"""Real-socket smoke test: proves the gateway streams incrementally (TTFT) and redacts live.

Starts a slow mock provider and the gateway on localhost, streams one response through the
gateway and prints when each redacted piece arrived. Run:  python smoke_streaming.py
"""

import asyncio
import json
import os
import time

os.environ["GATEWAY_AUTOSTART"] = "0"

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

import gateway
from mock_provider import token_events

PIECES = ["Hello! ", "Reach me at jo", "hn.doe@exa", "mple.com ", "or SSN 123-", "45-6789. ", "Thanks ", "and bye."]
TOKEN_DELAY = 0.2


def provider_app() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def completions():
        async def gen():
            for ev in token_events(PIECES):
                await asyncio.sleep(TOKEN_DELAY)
                yield ev

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


async def serve(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    return server, task


async def main() -> None:
    up, up_task = await serve(provider_app(), 9301)
    gw_app = gateway.create_app("http://127.0.0.1:9301/v1/chat/completions")
    gw, gw_task = await serve(gw_app, 9302)

    t0 = time.perf_counter()
    arrivals, text = [], ""
    async with httpx.AsyncClient(timeout=30) as c:
        async with c.stream("POST", "http://127.0.0.1:9302/v1/chat/completions", json={"messages": []}) as r:
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for ch in json.loads(line[6:])["choices"]:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        arrivals.append(time.perf_counter() - t0)
                        text += piece
                        print(f"{arrivals[-1]:5.2f}s  {piece!r}")
    total = time.perf_counter() - t0
    print(f"\nfull text: {text!r}")
    print(f"first token after {arrivals[0]:.2f}s, stream finished after {total:.2f}s")

    assert "example.com" not in text and "6789" not in text, "PII leaked!"
    assert text.count("[REDACTED]") == 2
    assert arrivals[0] < total / 3, "gateway is buffering the whole response"
    print("OK: PII redacted and output streamed incrementally")

    up.should_exit = gw.should_exit = True
    await asyncio.gather(up_task, gw_task)


if __name__ == "__main__":
    asyncio.run(main())
