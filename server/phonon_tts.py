"""Phonon TTS (Gradium) as a Pipecat service: local, CPU-only, streaming speech synthesis.

Pipecat has no Phonon integration, so this wraps the ``ptts`` runtime. Phonon streams audio
in 80 ms frames while it generates, so the first sound comes out within tens of milliseconds
even on a Raspberry Pi class CPU.

The model is downloaded from Hugging Face on first use (``gradium/phonon-40m-fr`` is gated:
accept its CC BY-NC 4.0 license and pass ``HF_TOKEN`` once), then read from the Hugging Face
cache. With ``HF_HUB_OFFLINE=1`` and a filled cache, synthesis needs no network and no token.
"""

import asyncio
import os
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator

import numpy as np
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

DEFAULT_MODEL = "hf://gradium/phonon-40m-fr"
DEFAULT_VOICE = "Tiphaine"
DEFAULT_QUANT = "q8"

# One loaded model per (model, lang, quant), shared by every conversation of the process:
# loading takes a few seconds, synthesis is serialized by the lock.
_models: dict[tuple[str, str, str], object] = {}
_models_lock = threading.Lock()


def load_model(model: str = DEFAULT_MODEL, lang: str = "fr", quant: str = DEFAULT_QUANT):
    """Load (or return the already loaded) Phonon model. Raises if ``ptts`` or the model is missing."""
    import ptts

    key = (model, lang, quant)
    with _models_lock:
        if key not in _models:
            threads = int(os.getenv("PHONON_THREADS") or 4)
            ptts.set_num_threads(threads)
            start = time.monotonic()
            _models[key] = ptts.TTS(model, lang=lang, quant=quant)
            logger.info(
                f"Phonon model {model} ({quant}, {threads} threads) loaded in "
                f"{time.monotonic() - start:.1f}s"
            )
        return _models[key]


class PhononTTSService(TTSService):
    """Local streaming TTS with a Phonon model (``ptts``)."""

    Settings = TTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        lang: str = "fr",
        quant: str = DEFAULT_QUANT,
        **kwargs,
    ):
        """Load the model (shared across instances) and set the voice.

        Args:
            model: ``hf://owner/name`` repo or local directory of the Phonon checkpoint.
            voice: Voice name from the checkpoint or the Phonon voice catalog.
            lang: Text normalization language (numbers, symbols, dates).
            quant: Weight format, e.g. ``q8`` or ``q4k``.
            **kwargs: Passed to ``TTSService``.
        """
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=self.Settings(model=model, voice=voice, language=None),
            **kwargs,
        )
        self._tts = load_model(model, lang, quant)
        self._voice = voice
        self._synth_lock = asyncio.Lock()

    def can_generate_metrics(self) -> bool:
        """Phonon reports TTFB and usage metrics."""
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Stream speech for ``text`` as audio frames."""
        async with self._synth_lock:
            stream = self._tts.stream(text, voice=self._voice)
            try:
                await self.start_tts_usage_metrics(text)
                async for frame in self._stream_audio_frames_from_iterator(
                    _int16_chunks(stream), in_sample_rate=stream.sample_rate, context_id=context_id
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
            except Exception as e:
                logger.error(f"{self} exception: {e}")
                yield ErrorFrame(error=f"Phonon TTS error: {e}")
            finally:
                # Stops the generation workers right away, e.g. when the user interrupts
                stream.close()
                await self.stop_ttfb_metrics()


async def _int16_chunks(stream: Iterator[np.ndarray]) -> AsyncIterator[bytes]:
    """Read the blocking ptts stream in a thread and convert float32 chunks to 16-bit PCM."""

    def next_chunk():
        try:
            return next(stream)
        except StopIteration:
            return None

    while True:
        pcm = await asyncio.to_thread(next_chunk)
        if pcm is None:
            return
        yield (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
