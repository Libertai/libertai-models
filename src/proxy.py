import asyncio
import json
import logging
from http import HTTPStatus
from typing import Annotated

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api_keys import KeysManager, check_api_key, require_api_key
from src.config import (
    AudioModelConfig,
    EmbeddingModelConfig,
    ImageEditModelConfig,
    ImageModelConfig,
    TextModelConfig,
    config,
)
from src.image_fetch import IMAGE_INLINE_PATHS, aclose_client, inline_remote_images
from src.image_generation import ImageModelManager
from src.interfaces.usage import TextUsageFullData, UserContext
from src.stream_usage import StreamUsageTracker
from src.tts_generation import TTSModelManager
from src.usage import extract_usage_info, extract_usage_info_from_raw, report_usage_event_task

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Proxy service"])

timeout = httpx.Timeout(timeout=600.0)  # 10 minutes
limits = httpx.Limits(
    max_connections=500,
    max_keepalive_connections=100,
    keepalive_expiry=30.0,  # Recycle idle connections after 30s
)


class ProxyRequest(BaseModel):
    model: str

    class Config:
        extra = "allow"  # Allow extra fields


client = httpx.AsyncClient(timeout=timeout, limits=limits)

# OpenAI completion paths that get usage reporting injected in stream_options (llama.cpp
# ignores the fields). Kept separate from IMAGE_INLINE_PATHS on purpose.
STREAM_USAGE_PATHS = ("v1/chat/completions", "v1/completions")
# Paths whose vLLM request schema reads `priority`. A client-sent value is always dropped
# so nobody can jump the queue; vLLM's Anthropic /v1/messages ignores the field.
PRIORITY_PATHS = ("v1/chat/completions", "v1/completions", "completions", "v1/responses", "v1/embeddings")


def _choices_per_prompt(body: dict) -> int:
    try:
        return max(int(body.get("n") or 1), 1)
    except (TypeError, ValueError, OverflowError):
        return 1


# Register image model configs with the manager
_image_manager = ImageModelManager()
for _model_id, _model_config in config.MODEL_CONFIGS.items():
    if isinstance(_model_config, (ImageModelConfig, ImageEditModelConfig)):
        _image_manager.register(_model_id, _model_config)

# Audio model configs are registered in tts_routes; this is the same singleton instance
_tts_manager = TTSModelManager()


@router.on_event("shutdown")
async def shutdown_event():
    await client.aclose()
    await aclose_client()


@router.get("/health/{model_name}")
async def proxy_health(request: Request, model_name: str):
    if model_name not in config.MODEL_CONFIGS:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail=f"Model '{model_name}' not configured")

    # Keys live in memory and arrive by push from libertai-api, so a fresh or
    # restarted gateway would 401 every request until then. Unhealthy keeps it
    # out of the healthy tier libertai-api routes to first.
    if not KeysManager().keys:
        return Response(
            content=json.dumps({"status": "error", "detail": "No API keys received yet"}).encode(),
            status_code=503,
            media_type="application/json",
        )

    model_config = config.MODEL_CONFIGS[model_name]

    # For image models, check if the in-process pipeline is loaded
    if isinstance(model_config, (ImageModelConfig, ImageEditModelConfig)):
        if _image_manager.is_loaded(model_name):
            return Response(
                content=json.dumps({"status": "ok"}).encode(),
                status_code=200,
                media_type="application/json",
            )
        elif _image_manager.is_capable(model_name):
            return Response(
                content=json.dumps({"status": "capable", "detail": "Model not loaded but can be loaded on demand"}).encode(),
                status_code=202,
                media_type="application/json",
            )
        else:
            return Response(
                content=json.dumps({"status": "error", "detail": "Image model not registered"}).encode(),
                status_code=503,
                media_type="application/json",
            )

    # For audio models, check if the in-process TTS pipeline is loaded
    if isinstance(model_config, AudioModelConfig):
        if _tts_manager.is_loaded(model_name):
            return Response(
                content=json.dumps({"status": "ok"}).encode(),
                status_code=200,
                media_type="application/json",
            )
        elif _tts_manager.is_capable(model_name):
            return Response(
                content=json.dumps(
                    {"status": "capable", "detail": "Model not loaded but can be loaded on demand"}
                ).encode(),
                status_code=202,
                media_type="application/json",
            )
        else:
            return Response(
                content=json.dumps({"status": "error", "detail": "Audio model not registered"}).encode(),
                status_code=503,
                media_type="application/json",
            )

    # For text and embedding models, proxy to the llamacpp /health endpoint
    url = f"{model_config.url}/health"

    headers = dict(request.headers)
    headers.pop("host", None)

    try:
        response: httpx.Response = await client.get(url, headers=headers)
    except Exception as e:
        logger.exception("proxy health forward to %s failed", url)
        raise HTTPException(status_code=500, detail=f"Error forwarding request: {type(e).__name__}: {e}")

    return Response(
        content=response.content,
        status_code=response.status_code,
        headers=dict(response.headers),
        media_type=response.headers.get("Content-Type", ""),
    )


@router.post("/{full_path:path}")
async def proxy_request(
    full_path: str,
    request: Request,
    proxy_request_data: ProxyRequest,
    token: Annotated[str, Depends(require_api_key)],
    background_tasks: BackgroundTasks,
):
    if (key_error := check_api_key(token)) is not None:
        return key_error

    # Get model from request
    model_name = proxy_request_data.model

    if model_name not in config.MODEL_CONFIGS:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail=f"Model '{model_name}' not found")

    model_config = config.MODEL_CONFIGS[model_name]

    if not isinstance(model_config, (TextModelConfig, EmbeddingModelConfig)):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST, detail="This endpoint is only for text and embedding models"
        )

    if full_path not in model_config.allowed_paths:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Invalid inference path")

    payment_payload = request.headers.get("x-payment") or None
    payment_requirements = request.headers.get("x-payment-requirements") or None

    user_context = UserContext(
        key=token,
        model_name=model_name,
        endpoint=full_path,
        payment_payload=payment_payload,
        payment_requirements=payment_requirements,
    )

    # Get the original request body & headers
    headers = dict(request.headers)
    body = await request.body()

    # Clean up headers
    headers.pop("host", None)

    # Two body rewrites can apply: inline remote image URLs (fetch + base64) so vLLM
    # never fetches them itself, and inject stream_options so streaming usage accounting
    # works, including for streams the client leaves early. Parse once (FastAPI already
    # parsed the body for the pydantic model, so request.json() is cached), mutate,
    # re-serialize once.
    want_inline = full_path in IMAGE_INLINE_PATHS
    want_stream_usage = full_path in STREAM_USAGE_PATHS
    want_priority = full_path in PRIORITY_PATHS
    usage_tracker: StreamUsageTracker | None = None
    if want_inline or want_stream_usage or want_priority:
        try:
            body_json = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            body_json = None
        body_changed = False
        if isinstance(body_json, dict):
            # Fetch/validation failures surface as 400; an unexpected bug forwards the
            # body unmodified rather than 500 (a 500 would make the api router fail over
            # on every replica).
            if want_inline:
                try:
                    body_json, inlined = await inline_remote_images(body_json)
                # Load-bearing: re-raise fetch 400s so they reach the client. Without
                # this they'd be caught by the except Exception below and the body
                # forwarded unmodified (defeating the SSRF/validation guards).
                except HTTPException:
                    raise
                except Exception:
                    logger.exception("image inline failed; forwarding request unmodified")
                    inlined = False
                body_changed = body_changed or inlined
            # stream_options injection is llama.cpp-safe (it ignores the field) and
            # stays gated to the OpenAI completion paths only. vLLM coerces both fields
            # leniently (1, "true", "off"...): any truthy `stream` may stream, and only a
            # real True `include_usage` is certain to return usage.
            if want_stream_usage and body_json.get("stream"):
                stream_options = body_json.get("stream_options") or {}
                if isinstance(stream_options, dict):
                    usage_tracker = StreamUsageTracker(
                        strip=stream_options.get("continuous_usage_stats") is not True,
                        choices_per_prompt=_choices_per_prompt(body_json),
                    )
                    for option in ("include_usage", "continuous_usage_stats"):
                        if stream_options.get(option) is not True:
                            stream_options[option] = True
                            body_json["stream_options"] = stream_options
                            body_changed = True
            if want_priority:
                if "priority" in body_json:
                    del body_json["priority"]
                    body_changed = True
                if model_name in config.PRIORITY_SCHEDULING_MODELS:
                    priority = KeysManager().priority(token)
                    if priority != 0:
                        body_json["priority"] = priority
                        body_changed = True
            if body_changed:
                body = json.dumps(body_json).encode()
                headers.pop("content-length", None)

    url = f"{model_config.url}/{full_path}"

    try:
        req = client.build_request("POST", url, content=body, headers=headers, params=request.query_params)
        response = await client.send(req, stream=True)

        if response.status_code >= 400:
            error_body = await response.aread()
            await response.aclose()
            # Forward the upstream error envelope byte-for-byte: OpenAI SDKs read
            # error.message/type/param, all of which unwrapping into FastAPI's
            # {"detail": ...} throws away. aread() has already decoded any
            # content-encoding, so only Content-Type is safe to carry over.
            if not error_body:
                error_body = json.dumps(
                    {
                        "error": {
                            "message": f"Upstream returned {response.status_code}",
                            "type": "upstream_error",
                            "code": response.status_code,
                        }
                    }
                ).encode()
            return Response(
                content=error_body,
                status_code=response.status_code,
                media_type=response.headers.get("Content-Type", "application/json"),
            )

        is_streaming_response = "text/event-stream" in response.headers.get("content-type", "")

        if is_streaming_response:

            async def generate_chunks():
                full_response_buffer = b""  # Buffer to collect all chunks
                client_left = False
                try:
                    async for chunk in response.aiter_bytes():
                        full_response_buffer += chunk
                        if usage_tracker is not None:
                            chunk = usage_tracker.feed(chunk)
                        if chunk:
                            yield chunk
                    if usage_tracker is not None and (rest := usage_tracker.flush()):
                        yield rest
                except (asyncio.CancelledError, GeneratorExit):
                    client_left = True
                    raise
                finally:
                    await response.aclose()
                    if usage_tracker is not None and usage_tracker.failed:
                        logger.warning("stream failed upstream, usage not reported")
                    elif background_tasks:
                        try:
                            usage = usage_tracker.interrupted_usage() if usage_tracker and client_left else None
                            if usage is None:
                                usage = extract_usage_info_from_raw(full_response_buffer, user_context)
                            usage_data = TextUsageFullData(**user_context.model_dump(), **usage.model_dump())
                            background_tasks.add_task(report_usage_event_task, usage_data)
                        except Exception:
                            logger.exception("streaming usage extraction failed")

            return StreamingResponse(
                content=generate_chunks(),
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.headers.get("Content-Type", ""),
            )
        else:
            response_bytes = await response.aread()
            await response.aclose()

            response_json = json.loads(response_bytes)

            if background_tasks:
                try:
                    usage_data = TextUsageFullData(
                        **user_context.model_dump(),
                        **extract_usage_info(response_json, user_context).model_dump(),
                    )
                    background_tasks.add_task(report_usage_event_task, usage_data)
                except Exception:
                    logger.exception("usage report failed")

            return Response(
                content=response_bytes,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.headers.get("Content-Type", ""),
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("proxy forward to %s failed", url)
        raise HTTPException(status_code=500, detail=f"Error forwarding request: {type(e).__name__}: {e}")
