import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI

from src import proxy
from src.api_keys import KeysManager
from src.config import TextModelConfig


def event(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def delta(completion: int, index: int = 0) -> bytes:
    usage = {"prompt_tokens": 31, "completion_tokens": completion}
    return event({"choices": [{"index": index, "delta": {"content": "x"}}], "usage": usage})


FINAL = event({"choices": [], "usage": {"prompt_tokens": 31, "completion_tokens": 3}})
DONE = b"data: [DONE]\n\n"


class Upstream(httpx.AsyncByteStream):
    def __init__(self, chunks, then=None):
        self.chunks, self.then = chunks, then

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.then == "hang":
            await asyncio.Event().wait()
        elif self.then:
            raise self.then


@pytest.fixture
def run(monkeypatch):
    """Drive the proxy over raw ASGI; `leave_after` closes the client after that many body chunks."""
    model = TextModelConfig(id="m", url="http://upstream.local", allowed_paths=["v1/chat/completions"])
    monkeypatch.setitem(proxy.config.MODEL_CONFIGS, "m", model)
    KeysManager().reset_keys({"k"})
    reported: list = []

    async def report(usage):
        reported.append((usage.input_tokens, usage.output_tokens))

    monkeypatch.setattr(proxy, "report_usage_event_task", report)
    app = FastAPI()
    app.include_router(proxy.router)

    async def go(upstream: Upstream, body: dict | None = None, leave_after: int | None = None):
        sent: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            sent.update(json.loads(request.content))
            return httpx.Response(200, stream=upstream, headers={"content-type": "text/event-stream"})

        monkeypatch.setattr(proxy, "client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        payload = json.dumps({"model": "m", "stream": True, "messages": [], **(body or {})}).encode()
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
            "query_string": b"", "root_path": "", "client": ("c", 1), "server": ("s", 80),
            "headers": [(b"authorization", b"Bearer k"), (b"content-type", b"application/json")],
        }
        received: list[bytes] = []
        gone = asyncio.Event()
        requests = iter([{"type": "http.request", "body": payload, "more_body": False}])

        async def receive():
            if (message := next(requests, None)) is not None:
                return message
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                received.append(message["body"])
                if len(received) == leave_after:
                    gone.set()

        await asyncio.wait_for(app(scope, receive, send), timeout=5)
        return b"".join(received), sent, reported

    return go


async def test_completed_stream_keeps_the_standard_format(run):
    out, sent, reported = await run(Upstream([delta(0), delta(3), FINAL, DONE]))
    assert sent["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
    plain = event({"choices": [{"index": 0, "delta": {"content": "x"}}]})
    assert out == plain + plain + FINAL + DONE
    assert reported == [(31, 3)]


async def test_client_asking_for_continuous_usage_receives_it(run):
    chunks = [delta(0), delta(3), FINAL, DONE]
    out, _, reported = await run(Upstream(chunks), {"stream_options": {"continuous_usage_stats": True}})
    assert out == b"".join(chunks)
    assert reported == [(31, 3)]


async def test_disconnect_reports_what_was_generated(run):
    _, _, reported = await run(Upstream([delta(0), delta(2)], then="hang"), leave_after=2)
    assert reported == [(31, 2)]


async def test_disconnect_counts_every_choice(run):
    upstream = Upstream([delta(2, index=0), delta(5, index=1)], then="hang")
    _, _, reported = await run(upstream, {"n": 2}, leave_after=2)
    assert reported == [(31, 7)]


@pytest.mark.parametrize("n", [None, 1, "1", "bad", [], float(1)])
async def test_any_n_value_is_tolerated(run, n):
    _, _, reported = await run(Upstream([delta(2)], then="hang"), {"n": n}, leave_after=1)
    assert reported == [(31, 2)]


async def test_stream_failed_by_the_engine_is_not_reported(run):
    error = event({"error": {"message": "engine died", "code": 500}})
    out, _, reported = await run(Upstream([delta(2), error, DONE]))
    assert error in out
    assert reported == []


async def test_stream_cut_by_the_upstream_is_not_reported(run):
    with pytest.raises(BaseException):  # noqa: B017
        await run(Upstream([delta(2)], then=httpx.ReadError("gone")))
    _, _, reported = await run(Upstream([delta(3), FINAL, DONE]))
    assert reported == [(31, 3)]


async def test_error_after_the_totals_does_not_drop_them(run):
    _, _, reported = await run(Upstream([delta(3), FINAL, event({"error": {"message": "late"}}), DONE]))
    assert reported == [(31, 3)]
