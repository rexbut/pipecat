"""Is there a voice in this sound? Silero VAD (shipped with Pipecat) on a whole clip.

Used twice for the satellites:

- on the 2 s before each wake word: without a voice (3D printer, appliance), the wake is
  refused and the satellite goes back to sleep without a sound;
- before the voiceprint check (``speaker_check``), which would otherwise score plain noise.

``WAKE_VOICE_FRAMES`` (default 5, 0 = off) is the number of 32 ms windows with a voice a
wake needs. Measured on 2026-12-22: 100 % of the owner's « Hey Claude » pass in a quiet
room, 95 % with the printer 10 dB below the voice, 78 % at 5 dB; 71 % of a night's false
wakes are refused.
"""

import os
import threading

import numpy as np
from loguru import logger

SR = 16000
WINDOW = 512  # 32 ms, what Silero takes at 16 kHz
CONFIDENCE = 0.5
WAKE_VOICE_FRAMES = int(os.getenv("WAKE_VOICE_FRAMES") or 5)

_model = None
_lock = threading.Lock()  # the model keeps a state from one window to the next


def confidences(samples: np.ndarray) -> np.ndarray:
    """Voice confidence (0 to 1) of each 32 ms window of 16 kHz float samples."""
    global _model
    with _lock:
        if _model is None:
            from pipecat.audio.vad.silero import SileroVADAnalyzer

            _model = SileroVADAnalyzer(sample_rate=SR)._model
        _model.reset_states()
        starts = range(0, len(samples) - WINDOW + 1, WINDOW)
        return np.array(
            [float(np.squeeze(_model(samples[i : i + WINDOW], SR))) for i in starts], dtype=np.float32
        )


def voiced(samples: np.ndarray) -> np.ndarray:
    """Only the windows with a voice, and their neighbours (word starts and ends)."""
    voice = confidences(samples) > CONFIDENCE
    if not voice.any():
        return samples[:0]
    keep = np.convolve(voice, np.ones(5), "same") > 0
    return samples[: len(keep) * WINDOW].reshape(-1, WINDOW)[keep].ravel()


def wake_has_voice(pcm: bytes) -> tuple[bool, int]:
    """(accepted, windows with a voice) for the sound before a wake; accepts when it can't tell."""
    if not pcm or WAKE_VOICE_FRAMES <= 0:
        return True, -1
    try:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        count = int((confidences(samples) > CONFIDENCE).sum())
    except Exception as e:
        logger.error(f"Voice activity unavailable, wake accepted: {type(e).__name__}: {e}")
        return True, -1
    return count >= WAKE_VOICE_FRAMES, count
