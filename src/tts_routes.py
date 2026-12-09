import asyncio
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from src.api_keys import check_api_key, require_api_key
from src.config import AudioModelConfig, config
from src.interfaces.usage import AudioUsage, AudioUsageFullData, UserContext
from src.tts_generation import AUDIO_FORMATS, TTSModelManager, synthesize
from src.usage import report_usage_event_task

router = APIRouter(tags=["Audio"])
tts_manager = TTSModelManager()
# cuBLAS handles are per-thread and allocate VRAM on first use: one fixed thread creates them
# once, while a fresh pool thread can fail with CUBLAS_STATUS_ALLOC_FAILED on a full GPU.
_tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

# Register audio model configs at import
for _model_id, _model_config in config.MODEL_CONFIGS.items():
    if isinstance(_model_config, AudioModelConfig):
        tts_manager.register(_model_id, _model_config)

MIN_SPEED = 0.25
MAX_SPEED = 4.0
MAX_INPUT_CHARS = 8192


class SpeechRequest(BaseModel):
    model: str
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0


def _validate(body: SpeechRequest) -> AudioModelConfig:
    if body.model not in config.MODEL_CONFIGS:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail=f"Model '{body.model}' not found")
    model_config = config.MODEL_CONFIGS[body.model]
    if not isinstance(model_config, AudioModelConfig):
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=f"Model '{body.model}' is not an audio model")
    if "v1/audio/speech" not in model_config.allowed_paths:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Invalid endpoint for this model")
    if not body.input or not body.input.strip():
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="input cannot be empty")
    if len(body.input) > MAX_INPUT_CHARS:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=f"input exceeds {MAX_INPUT_CHARS} characters")
    if body.response_format not in AUDIO_FORMATS:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=f"response_format '{body.response_format}' not supported; use one of: {', '.join(AUDIO_FORMATS)}",
        )
    if not (MIN_SPEED <= body.speed <= MAX_SPEED):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST, detail=f"speed must be between {MIN_SPEED} and {MAX_SPEED}"
        )
    return model_config


def _track_usage(
    token: str, model_name: str, character_count: int, raw_request: Request, background_tasks: BackgroundTasks
) -> None:
    try:
        # x402 requests carry the payment to settle from this usage report.
        user_context = UserContext(
            key=token,
            model_name=model_name,
            endpoint="v1/audio/speech",
            payment_payload=raw_request.headers.get("x-payment") or None,
            payment_requirements=raw_request.headers.get("x-payment-requirements") or None,
        )
        usage_data = AudioUsageFullData(
            **user_context.model_dump(),
            **AudioUsage(input_tokens=character_count).model_dump(),
        )
        background_tasks.add_task(report_usage_event_task, usage_data)
    except Exception as e:
        print(f"Exception occurred during usage report: {e!s}")


@router.post("/v1/audio/speech")
async def create_speech(
    body: SpeechRequest,
    raw_request: Request,
    background_tasks: BackgroundTasks,
    token: Annotated[str, Depends(require_api_key)],
) -> Response:
    if (key_error := check_api_key(token)) is not None:
        return key_error
    model_config = _validate(body)
    voice = body.voice or model_config.default_voice

    def _blocking() -> bytes:
        pipeline, inference_lock = tts_manager.acquire(body.model)
        try:
            with inference_lock:
                return synthesize(pipeline, body.input, voice, body.speed, body.response_format)
        finally:
            tts_manager.release(body.model)

    loop = asyncio.get_running_loop()
    try:
        audio = await loop.run_in_executor(_tts_executor, _blocking)
    except Exception as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR, detail=f"TTS synthesis failed: {e!s}")

    _track_usage(token, body.model, len(body.input), raw_request, background_tasks)
    return Response(content=audio, media_type=AUDIO_FORMATS[body.response_format][2])
