import json

import httpx
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from src import proxy
from src.api_keys import KeysManager
from src.config import EmbeddingModelConfig, TextModelConfig

PATHS = ["v1/chat/completions", "v1/completions", "completions", "v1/responses", "v1/messages"]


@pytest.fixture
def client_and_capture(monkeypatch):
    for model_id in ("prio", "fcfs"):
        monkeypatch.setitem(
            proxy.config.MODEL_CONFIGS,
            model_id,
            TextModelConfig(id=model_id, url="http://upstream.local", allowed_paths=PATHS),
        )
    monkeypatch.setitem(
        proxy.config.MODEL_CONFIGS,
        "embed",
        EmbeddingModelConfig(id="embed", url="http://upstream.local", allowed_paths=["v1/embeddings"]),
    )
    monkeypatch.setattr(proxy.config, "PRIORITY_SCHEDULING_MODELS", {"prio", "embed"})
    KeysManager().reset_keys({"payg", "free", "sub"}, priorities={"payg": -1, "free": 1})
    monkeypatch.setattr(proxy, "report_usage_event_task", lambda *a, **k: None)

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True}, headers={"content-type": "application/json"})

    monkeypatch.setattr(proxy, "client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    app = FastAPI()
    app.include_router(proxy.router)
    return TestClient(app), captured


def _post(tc, path, key, body):
    resp = tc.post(f"/{path}", headers={"Authorization": f"Bearer {key}"}, json=body)
    assert resp.status_code == 200


@pytest.mark.parametrize(("key", "expected"), [("payg", -1), ("free", 1)])
@pytest.mark.parametrize(
    ("path", "model"),
    [
        ("v1/chat/completions", "prio"),
        ("v1/completions", "prio"),
        ("completions", "prio"),
        ("v1/responses", "prio"),
        ("v1/embeddings", "embed"),
    ],
)
def test_priority_injected_on_priority_model(client_and_capture, key, expected, path, model):
    tc, captured = client_and_capture
    _post(tc, path, key, {"model": model, "input": "hi"})
    assert captured["body"]["priority"] == expected


def test_default_priority_key_gets_no_field(client_and_capture):
    tc, captured = client_and_capture
    _post(tc, "v1/chat/completions", "sub", {"model": "prio", "messages": []})
    assert "priority" not in captured["body"]


@pytest.mark.parametrize("path", ["v1/chat/completions", "completions"])
def test_client_priority_is_replaced(client_and_capture, path):
    tc, captured = client_and_capture
    _post(tc, path, "free", {"model": "prio", "messages": [], "priority": -100})
    assert captured["body"]["priority"] == 1


@pytest.mark.parametrize("key", ["payg", "free", "sub"])
def test_fcfs_model_never_gets_priority(client_and_capture, key):
    tc, captured = client_and_capture
    _post(tc, "v1/chat/completions", key, {"model": "fcfs", "messages": [], "priority": -100})
    assert "priority" not in captured["body"]


def test_messages_path_untouched(client_and_capture):
    tc, captured = client_and_capture
    _post(tc, "v1/messages", "payg", {"model": "prio", "messages": [], "max_tokens": 1})
    assert "priority" not in captured["body"]
