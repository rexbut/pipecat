"""NVIDIA Parakeet TDT 0.6B v3 as a Pipecat service: local, CPU-only, multilingual speech-to-text.

Pipecat has no Parakeet integration, so this wraps ``onnx-asr`` (int8 ONNX export of the model).
It is a segmented service: the pipeline's VAD marks where the user stops speaking, then the
whole segment is transcribed at once, in about 0.3 s for a voice command on an RK3588.

The model (``istupakov/parakeet-tdt-0.6b-v3-onnx``, CC BY 4.0, not gated) is downloaded from
Hugging Face on first use, then read from the Hugging Face cache; with ``HF_HUB_OFFLINE=1`` and
a filled cache, no network is needed.
"""

import asyncio
import os
import threading
import time
from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
SAMPLE_RATE = 16000
# P99 time from end of speech to transcript, measured on an RK3588 (4 big cores) for voice
# commands: 0.23 to 0.32 s. Pipecat uses it to time turn detection.
PARAKEET_TTFS_P99 = 0.35

# One loaded model per (model, quantization), shared by every conversation of the process
_models: dict[tuple[str, str], object] = {}
_models_lock = threading.Lock()


def load_model(model: str = DEFAULT_MODEL, quantization: str = "int8"):
    """Load (or return the already loaded) Parakeet model. Raises if onnx-asr or the model is missing."""
    import onnx_asr
    import onnxruntime as ort

    key = (model, quantization)
    with _models_lock:
        if key not in _models:
            threads = int(os.getenv("PARAKEET_THREADS") or 4)
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            start = time.monotonic()
            _models[key] = onnx_asr.load_model(
                model, quantization=quantization or None, sess_options=options
            )
            logger.info(
                f"Parakeet model {model} ({quantization}, {threads} threads) loaded in "
                f"{time.monotonic() - start:.1f}s"
            )
        return _models[key]


class ParakeetSTTService(SegmentedSTTService):
    """Local segmented STT with Parakeet TDT 0.6B v3 (25 European languages, French included)."""

    Settings = STTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        quantization: str = "int8",
        language: Language = Language.FR,
        **kwargs,
    ):
        """Load the model (shared across instances).

        Args:
            model: onnx-asr model name or local path.
            quantization: ``int8`` (fast on CPU) or empty for full precision.
            language: Language reported on transcriptions (the model detects it by itself).
            **kwargs: Passed to ``SegmentedSTTService``.
        """
        kwargs.setdefault("ttfs_p99_latency", PARAKEET_TTFS_P99)
        super().__init__(settings=self.Settings(model=model, language=language), **kwargs)
        self._model = load_model(model, quantization)
        self._language = language
        self._lock = asyncio.Lock()

    @property
    def wants_wav_segments(self) -> bool:
        """Receive segments as raw 16-bit PCM, which the model reads directly."""
        return False

    @property
    def segment_sample_rate(self) -> int:
        """Receive segments at 16 kHz, the rate Parakeet reads."""
        return SAMPLE_RATE

    def can_generate_metrics(self) -> bool:
        """Parakeet reports processing metrics."""
        return True

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Hook for tracing."""

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Transcribe one speech segment (16 kHz, 16-bit mono PCM)."""
        await self.start_processing_metrics()
        pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        try:
            async with self._lock:
                text = await asyncio.to_thread(self._model.recognize, pcm, sample_rate=SAMPLE_RATE)
        except Exception as e:
            logger.error(f"{self} exception: {e}")
            yield ErrorFrame(error=f"Parakeet STT error: {e}")
            return
        finally:
            await self.stop_processing_metrics()
        text = (text or "").strip()
        if text:
            await self._handle_transcription(text, True, self._language)
            logger.debug(f"Transcription: [{text}]")
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), self._language)
