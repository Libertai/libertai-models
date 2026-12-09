import io
import threading
from typing import Any, ClassVar, Optional

try:
    import numpy as np
    import soundfile as sf  # type: ignore
    import torch
    from kokoro import KPipeline  # type: ignore

    KOKORO_AVAILABLE = True
except ImportError:
    KOKORO_AVAILABLE = False
    np = None  # type: ignore
    sf = None  # type: ignore
    torch = None  # type: ignore
    KPipeline = None  # type: ignore


class TTSModelManager:
    """Singleton managing Kokoro TTS pipelines with on-demand loading.

    Mirrors ImageModelManager: refcounted load, per-model inference lock, OOM eviction.
    Kokoro pipelines are not guaranteed thread-safe, so the inference lock serializes
    synthesis per model.
    """

    _instance: Optional["TTSModelManager"] = None
    _pipelines: ClassVar[dict[str, Any]] = {}
    _refcounts: ClassVar[dict[str, int]] = {}
    _model_configs: ClassVar[dict[str, Any]] = {}  # AudioModelConfig
    _inference_locks: ClassVar[dict[str, threading.Lock]] = {}
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "TTSModelManager":
        # dict/lock ClassVars are already fresh {} at class-definition time; this is a
        # singleton (created once), so no per-instance re-init is needed here.
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(self, model_id: str, model_config: Any) -> None:
        self._model_configs[model_id] = model_config

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._pipelines

    def is_capable(self, model_id: str) -> bool:
        return model_id in self._model_configs

    def _load(self, model_id: str) -> None:
        cfg = self._model_configs[model_id]
        self._pipelines[model_id] = KPipeline(lang_code=cfg.lang_code, repo_id=cfg.local_path)

    def _unload_all_except(self, keep_model_id: str) -> None:
        for mid in list(self._pipelines.keys()):
            if mid == keep_model_id:
                continue
            if self._refcounts.get(mid, 0) > 0:
                continue
            del self._pipelines[mid]
            if mid in self._inference_locks:
                del self._inference_locks[mid]
        if KOKORO_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def acquire(self, model_id: str) -> tuple[Any, threading.Lock]:
        """Get (pipeline, inference_lock) with refcount increment.

        Caller MUST call release() when done and hold the inference_lock during synthesis.
        """
        with self._lock:
            if model_id not in self._model_configs:
                raise RuntimeError(f"Model '{model_id}' not registered")
            if model_id not in self._pipelines:
                try:
                    self._load(model_id)
                except Exception as e:
                    if "out of memory" in str(e).lower() or (
                        KOKORO_AVAILABLE and isinstance(e, torch.cuda.OutOfMemoryError)
                    ):
                        self._unload_all_except(model_id)
                        self._load(model_id)
                    else:
                        raise
            if model_id not in self._inference_locks:
                self._inference_locks[model_id] = threading.Lock()
            self._refcounts[model_id] = self._refcounts.get(model_id, 0) + 1
            return self._pipelines[model_id], self._inference_locks[model_id]

    def release(self, model_id: str) -> None:
        with self._lock:
            if model_id in self._refcounts:
                self._refcounts[model_id] = max(0, self._refcounts[model_id] - 1)


SAMPLE_RATE = 24000

# OpenAI response_format -> (libsndfile format, subtype, media type). pcm is OpenAI's raw
# 24kHz 16-bit signed little-endian; opus must be at a rate Opus supports (24kHz is).
AUDIO_FORMATS: dict[str, tuple[str, str, str]] = {
    "mp3": ("MP3", "MPEG_LAYER_III", "audio/mpeg"),
    "opus": ("OGG", "OPUS", "audio/ogg"),
    "flac": ("FLAC", "PCM_16", "audio/flac"),
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "pcm": ("RAW", "PCM_16", "audio/pcm"),
}


def encode_audio(waveform: Any, response_format: str) -> bytes:
    """Encode a 24kHz mono float waveform in one of AUDIO_FORMATS."""
    file_format, subtype, _media_type = AUDIO_FORMATS[response_format]
    # libsndfile rejects an explicit endianness for every container but RAW
    endian = "LITTLE" if file_format == "RAW" else None
    buf = io.BytesIO()
    sf.write(buf, waveform, SAMPLE_RATE, format=file_format, subtype=subtype, endian=endian)
    return buf.getvalue()


def synthesize(pipeline: Any, text: str, voice: str, speed: float, response_format: str) -> bytes:
    """Run Kokoro and return the audio (24kHz mono) encoded as response_format.

    Verified shape (Phase 0, kokoro 0.9.4): each yielded Result is
    (graphemes: str, phonemes: str, audio: torch.Tensor) at 24kHz.
    """
    segments = []
    for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
        segments.append(np.asarray(audio, dtype=np.float32))
    if not segments:
        raise RuntimeError("Kokoro produced no audio")
    return encode_audio(np.concatenate(segments), response_format)
