import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import tts_routes
from src.api_keys import KeysManager
from src.config import AudioModelConfig


@pytest.fixture
def client(monkeypatch):
    cfg = AudioModelConfig(
        id="kokoro",
        local_path="hexgrad/Kokoro-82M",
        allowed_paths=["v1/audio/speech"],
        default_voice="af_heart",
    )
    monkeypatch.setattr(tts_routes.config, "MODEL_CONFIGS", {"kokoro": cfg})
    KeysManager().reset_keys({"good"})
    app = FastAPI()
    app.include_router(tts_routes.router)
    return TestClient(app)


def _post(client, body, token="good"):
    return client.post("/v1/audio/speech", json=body, headers={"Authorization": f"Bearer {token}"})


def test_rejects_bad_api_key(client):
    r = _post(client, {"model": "kokoro", "input": "hi"}, token="bad")
    assert r.status_code == 401


def test_rejects_unknown_model(client):
    r = _post(client, {"model": "nope", "input": "hi"})
    assert r.status_code == 404


def test_rejects_empty_input(client):
    r = _post(client, {"model": "kokoro", "input": "   "})
    assert r.status_code == 400


def test_rejects_unsupported_format(client):
    r = _post(client, {"model": "kokoro", "input": "hi", "response_format": "aac"})
    assert r.status_code == 400
    assert "mp3" in r.json()["detail"]


@pytest.mark.parametrize(
    ("response_format", "media_type"),
    [("mp3", "audio/mpeg"), ("opus", "audio/ogg"), ("flac", "audio/flac"), ("wav", "audio/wav"), ("pcm", "audio/pcm")],
)
def test_returns_requested_format(client, monkeypatch, response_format, media_type):
    import threading

    synthesized = []
    monkeypatch.setattr(tts_routes, "report_usage_event_task", lambda usage: None)
    monkeypatch.setattr(tts_routes.tts_manager, "acquire", lambda model: (None, threading.Lock()))
    monkeypatch.setattr(tts_routes.tts_manager, "release", lambda model: None)
    monkeypatch.setattr(tts_routes, "synthesize", lambda *args: synthesized.append(args[-1]) or b"audio")

    r = _post(client, {"model": "kokoro", "input": "hi", "response_format": response_format})
    assert r.status_code == 200
    assert r.headers["content-type"] == media_type
    assert synthesized == [response_format]


def test_rejects_out_of_range_speed(client):
    r = _post(client, {"model": "kokoro", "input": "hi", "speed": 9.0})
    assert r.status_code == 400


def test_usage_report_carries_x402_payment(client, monkeypatch):
    reported = []

    async def _report(usage):
        reported.append(usage)

    monkeypatch.setattr(tts_routes, "report_usage_event_task", _report)
    monkeypatch.setattr(tts_routes.tts_manager, "acquire", lambda model: (None, __import__("threading").Lock()))
    monkeypatch.setattr(tts_routes.tts_manager, "release", lambda model: None)
    monkeypatch.setattr(tts_routes, "synthesize", lambda *args: b"RIFF")

    r = client.post(
        "/v1/audio/speech",
        json={"model": "kokoro", "input": "hello"},
        headers={"Authorization": "Bearer good", "x-payment": "sig", "x-payment-requirements": '{"scheme":"exact"}'},
    )
    assert r.status_code == 200
    (usage,) = reported
    assert usage.payment_payload == "sig"
    assert usage.payment_requirements == '{"scheme":"exact"}'
    assert usage.input_tokens == 5


def test_synthesis_always_runs_on_the_same_thread(client, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    threads = set()

    def _synth(*args):
        threads.add(threading.get_ident())
        time.sleep(0.05)
        return b"RIFF"

    monkeypatch.setattr(tts_routes, "report_usage_event_task", lambda usage: None)
    monkeypatch.setattr(tts_routes.tts_manager, "acquire", lambda model: (None, threading.Lock()))
    monkeypatch.setattr(tts_routes.tts_manager, "release", lambda model: None)
    monkeypatch.setattr(tts_routes, "synthesize", _synth)

    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: _post(client, {"model": "kokoro", "input": "hello"}).status_code, range(8)))
    assert codes == [200] * 8
    assert len(threads) == 1
