import json

import httpx
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from src import proxy
from src.api_keys import KeysManager
from src.config import TextModelConfig

PATHS = ["v1/chat/completions", "v1/completions"]


@pytest.fixture
def forwarded(monkeypatch):
    """Post a body through the proxy and return the JSON the upstream received."""
    model = TextModelConfig(id="textmodel", url="http://upstream.local", allowed_paths=PATHS)
    monkeypatch.setitem(proxy.config.MODEL_CONFIGS, "textmodel", model)
    KeysManager().reset_keys({"k"})
    monkeypatch.setattr(proxy, "report_usage_event_task", lambda *a, **k: None)
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(proxy, "client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    app = FastAPI()
    app.include_router(proxy.router)
    tc = TestClient(app)

    def post(body: dict, path: str = "v1/chat/completions") -> dict:
        resp = tc.post(f"/{path}", headers={"Authorization": "Bearer k"}, json={"model": "textmodel", **body})
        assert resp.status_code == 200
        return captured["body"]

    return post


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("stream", [True, 1, 1.0, "true", "1", "yes", "on", "t"])
def test_usage_requested_for_every_stream_value_vllm_accepts(forwarded, path, stream):
    body = forwarded({"stream": stream}, path)
    assert body["stream_options"]["include_usage"] is True


@pytest.mark.parametrize("include_usage", [False, None, 0, "false", "0", "no", "off", "true"])
def test_include_usage_is_always_a_real_true(forwarded, include_usage):
    body = forwarded({"stream": True, "stream_options": {"include_usage": include_usage}})
    assert body["stream_options"]["include_usage"] is True


def test_other_stream_options_are_kept(forwarded):
    body = forwarded({"stream": True, "stream_options": {"continuous_usage_stats": True}})
    assert body["stream_options"] == {"continuous_usage_stats": True, "include_usage": True}


@pytest.mark.parametrize("body", [{}, {"stream": False}, {"stream": None}, {"stream": 0}])
def test_non_streaming_request_gets_no_stream_options(forwarded, body):
    # vLLM rejects stream_options on a request that does not stream.
    assert "stream_options" not in forwarded(body)


def test_malformed_stream_options_reach_the_upstream_validator(forwarded):
    assert forwarded({"stream": True, "stream_options": "x"})["stream_options"] == "x"
