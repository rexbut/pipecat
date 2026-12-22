"""Voice check before sensitive actions: is it the owner of the house who asks?

A TV, a radio or a video can say « Hey Jarvis, lis-moi mes mails »: the sensitive tools
(mail, calendar changes, stock changes, what the assistant remembers...) first compare the
voice that just spoke to the satellite with the owner's voiceprint.

- ``SpeechBuffer`` (a frame processor right after the transport input) keeps the last
  seconds of the satellite's sound, with the time of the last wake word.
- ``VoiceCheck.check()`` takes the speech of the last few seconds (loud enough, since the
  last wake, and a voice for ``voice_activity``), computes its embedding with the ReDimNet speaker model (ONNX) and its cosine
  similarity with the voiceprint. At or above the threshold, the action goes on.
- ``guard()`` wraps a tool's handler: when the voice is not recognised the tool is not
  run and the model is told to ask the user to repeat the request himself; the check
  then covers both sentences.

Files, in ``SPEAKER_DIR`` (default ``/data/empreinte``): ``redimnet_m_vb2.onnx`` (the
model, features in -> 192-value embedding) and ``empreinte.json`` (``{"vecteur": [...],
"seuil": 0.5}``), made on the training PC from the owner's recordings.

Only satellite sessions are checked: a session without a satellite (the web client on
the owner's PC) has no ``voice`` and runs the tools as before. If the model or the
voiceprint is missing, sensitive tools are refused (fail closed).
"""

import asyncio
import json
import os
import re
import time
from collections import deque
from pathlib import Path

import numpy as np
from loguru import logger
from pipecat.frames.frames import Frame, InputAudioRawFrame, InputTransportMessageFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from speaker_features import features
from voice_activity import voiced

SPEAKER_DIR = Path(os.getenv("SPEAKER_DIR") or "/data/empreinte")
MODEL_FILE = SPEAKER_DIR / "redimnet_m_vb2.onnx"
PRINT_FILE = SPEAKER_DIR / "empreinte.json"

SR = 16000
KEEP_S = 30.0          # sound kept
WINDOW_S = 20.0        # speech looked at before a sensitive action
MIN_SPEECH_S = 0.8     # below this, too little voice to tell
MIN_ECHO_SPEECH_S = 0.4  # same, to tell the owner from the bot's echo (turn_start.py)
SPEECH_MARGIN_DB = 8.0  # a chunk is speech when this far above the noise floor
MAX_GATE_DB = -38.0

# Tools checked by default, by name; a server can add its own with ``voice_check``
DEFAULT_PROTECTED = [r"^valider_amelioration$"]


class SpeechBuffer(FrameProcessor):
    """Keeps the satellite's recent sound and the time of its last wake word."""

    def __init__(self):
        super().__init__()
        self._chunks: deque[tuple[float, bytes, float]] = deque()  # (time, pcm, level dB)
        self._floor = -60.0
        self.last_wake = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Record microphone audio and wake events; pass every frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame) and frame.sample_rate == SR:
            self._add(frame.audio)
        elif isinstance(frame, InputTransportMessageFrame) and isinstance(frame.message, dict):
            if frame.message.get("event") == "wake":
                self.last_wake = time.monotonic()
        await self.push_frame(frame, direction)

    def _add(self, pcm: bytes):
        now = time.monotonic()
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        level = 10 * np.log10(np.mean(x * x) + 1e-12) if len(x) else -120.0
        # noise floor: follows drops at once, rises slowly (2 dB/s); the digital silence
        # the satellite sends while the bot speaks does not count
        if level > -90:
            if level < self._floor:
                self._floor = level
            else:
                self._floor += 2.0 * len(x) / SR
        self._chunks.append((now, pcm, level))
        while self._chunks and now - self._chunks[0][0] > KEEP_S:
            self._chunks.popleft()

    def recent_speech(self, window_s: float = WINDOW_S) -> np.ndarray:
        """Speech of the last ``window_s`` seconds since the last wake, as float samples."""
        now = time.monotonic()
        start = max(now - window_s, self.last_wake - 1.0)
        # a voice is at least SPEECH_MARGIN_DB over the floor; in a loud room (TV) the gate
        # stays at MAX_GATE_DB so the owner's voice is not dropped (the TV then weighs in
        # and the check fails: refusing is the safe side)
        gate = min(max(self._floor + SPEECH_MARGIN_DB, -55.0), MAX_GATE_DB)
        parts = [pcm for t, pcm, level in self._chunks if t >= start and level > gate]
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(b"".join(parts), dtype=np.int16).astype(np.float32) / 32768


    def since(self, start: float) -> np.ndarray:
        """All the sound since ``start`` (``time.monotonic()``), as float samples."""
        pcm = b"".join(p for t, p, _ in self._chunks if t >= start)
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768


class _Model:
    """The speaker model and the voiceprint, loaded once."""

    session = None
    reference: np.ndarray | None = None
    threshold = 0.5
    error = ""

    @classmethod
    def load(cls) -> bool:
        if cls.session is not None:
            return True
        try:
            import onnxruntime as ort

            info = json.loads(PRINT_FILE.read_text("utf-8"))
            ref = np.asarray(info["vecteur"], dtype=np.float32)
            cls.reference = ref / np.linalg.norm(ref)
            cls.threshold = float(info.get("seuil", 0.5))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            cls.session = ort.InferenceSession(str(MODEL_FILE), opts, providers=["CPUExecutionProvider"])
            logger.info(f"Voice check ready (threshold {cls.threshold:.2f})")
            return True
        except Exception as e:
            cls.error = f"{type(e).__name__}: {e}"
            logger.error(f"Voice check unavailable: {cls.error}")
            return False

    @classmethod
    def score(cls, samples: np.ndarray) -> float:
        emb = cls.session.run(None, {"feats": features(samples)[None]})[0][0]
        return float(emb @ cls.reference / np.linalg.norm(emb))


class VoiceCheck:
    """The voice check of one satellite session."""

    def __init__(self, buffer: SpeechBuffer):
        self.buffer = buffer

    async def score_since(self, start: float) -> tuple[float | None, float]:
        """(similarity with the owner, seconds of voice) of the sound since ``start``.

        None when it can't tell: no model, or less than ``MIN_ECHO_SPEECH_S`` of voice.
        """

        def score() -> tuple[float | None, float]:
            if not _Model.load():
                return None, 0.0
            speech = voiced(self.buffer.since(start))
            secs = len(speech) / SR
            return (_Model.score(speech) if secs >= MIN_ECHO_SPEECH_S else None), secs

        return await asyncio.to_thread(score)

    async def check(self, action: str) -> tuple[bool, str]:
        """True when the recent speech is the owner's; else False and why."""
        if not await asyncio.to_thread(_Model.load):
            return False, "vérification de la voix indisponible"
        # loud enough is not enough: a 3D printer scored 0.47 against the voiceprint
        speech = await asyncio.to_thread(voiced, self.buffer.recent_speech())
        secs = len(speech) / SR
        if secs < MIN_SPEECH_S:
            logger.info(f"Voice check for {action}: only {secs:.1f}s of speech, refused")
            return False, "pas assez de parole entendue pour reconnaître la voix"
        t0 = time.monotonic()
        score = await asyncio.to_thread(_Model.score, speech)
        ok = score >= _Model.threshold
        logger.info(
            f"Voice check for {action}: score {score:.2f} (threshold {_Model.threshold:.2f}) "
            f"on {secs:.1f}s of speech, {(time.monotonic() - t0) * 1000:.0f} ms -> {'OK' if ok else 'REFUSED'}"
        )
        return ok, "" if ok else "voix non reconnue"


REFUSAL = (
    "Action refusée : {why}. Ne l'exécute pas. Dis à l'utilisateur, en une phrase, que tu "
    "ne reconnais pas sa voix et demande-lui de répéter sa demande lui-même, en entier ; "
    "s'il la répète, rappelle l'outil."
)


async def voice_allows(params, action: str) -> bool:
    """For a tool handler: True when it may go on; otherwise answers the model and returns False."""
    voice: VoiceCheck | None = getattr(params.app_resources, "voice", None)
    if voice is None:
        return True  # not a satellite session (web client on the owner's PC)
    ok, why = await voice.check(action)
    if not ok:
        await params.result_callback({"erreur": REFUSAL.format(why=why)})
    return ok


def guard(name: str, handler):
    """A handler that runs ``handler`` only when the voice check passes."""

    async def checked(params):
        if await voice_allows(params, name):
            await handler(params)

    return checked


def is_protected(name: str, patterns: list[str]) -> bool:
    """True when a tool name matches one of the patterns (regular expressions)."""
    return any(re.search(p, name) for p in patterns)
