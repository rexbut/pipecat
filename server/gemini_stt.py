"""Gemini transcription driven by the bot's local voice detection.

Pipecat's ``GeminiSTTService`` streams the microphone to Gemini for as long as the client is
connected, silences included, and lets Gemini detect speech itself. Gemini bills every second
of audio it receives, so a satellite left listening all day would cost about 7 $ a day.

``LocalVADGeminiSTTService`` keeps every detection local: the pipeline's Silero VAD decides
when the user starts and stops speaking (Smart Turn, also local, decides when the turn ends),
Gemini's own activity detection is turned off, and Gemini only receives the audio of each
utterance, framed by ``activity_start`` / ``activity_end``. A short pre-roll buffer covers the
time the VAD needs to notice speech, so the first syllables are not lost. The Live session is
opened on the first utterance and closed after 30 s without speech, so a client that stays
connected without speaking uses no Gemini session either.

A final transcript can get lost (12 of 31 sentences with ``gemini-transcribe-live-1`` on
2026-12-22, none with ``gemini-3.5-transcribe-live``); the bot then waited 5 s and dropped the
sentence. After ``FINAL_WAIT_SECS`` the last interim transcript is used in its place.
"""

import asyncio
import time
from collections import deque

from google.genai.types import (
    AutomaticActivityDetection,
    Blob,
    LiveConnectConfig,
    RealtimeInputConfig,
)
from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.google.gemini_live.stt import MAX_CONSECUTIVE_FAILURES, GeminiSTTService
from pipecat.services.stt_service import STTService

# Audio kept from before the VAD reports speech: Silero needs ~0.2 s of speech to report it,
# then the event travels back up the pipeline.
PREROLL_SECS = 1.0
# Audio still sent after the VAD reports the end of speech. Not needed: the VAD reports the
# end after 0.2 s of silence, which Gemini already gets, and each extra second delays the reply.
TAIL_SECS = 0.0
# Close the Live session after this long without speech; the next utterance reopens it (~0.3 s).
# Gemini itself aborts a session left without audio after 45 to 90 s.
IDLE_DISCONNECT_SECS = 30.0
# Finals come 0.1 to 0.35 s after the end of the activity; later than this, it is lost.
FINAL_WAIT_SECS = 1.0


class LocalVADGeminiSTTService(GeminiSTTService):
    """Gemini Live transcription fed only while the local VAD hears speech."""

    def __init__(
        self,
        *,
        preroll_secs: float = PREROLL_SECS,
        tail_secs: float = TAIL_SECS,
        idle_disconnect_secs: float = IDLE_DISCONNECT_SECS,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            preroll_secs: Seconds of audio kept from before speech is detected.
            tail_secs: Seconds of audio still sent after the end of speech.
            idle_disconnect_secs: Seconds without speech before the Live session is closed.
            **kwargs: Passed to ``GeminiSTTService`` (api_key, settings...).
        """
        super().__init__(**kwargs)
        self._preroll_secs = preroll_secs
        self._idle_disconnect_secs = idle_disconnect_secs
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._tail_secs = tail_secs
        self._tail_left = 0
        self._speaking = False  # the local VAD hears speech
        self._active = False  # a Gemini activity is open (speech, then the tail)
        self._opening = False  # _start_activity is opening the session and will start the activity
        self._last_speech = time.monotonic()
        self._connection_lock = asyncio.Lock()
        self._idle_task: asyncio.Task | None = None
        self._interim: InterimTranscriptionFrame | None = None  # last one of this utterance
        self._final_task: asyncio.Task | None = None
        self._replaced = ""  # interim used as a final: a late final repeats it

    async def setup(self, setup: FrameProcessorSetup):
        """Set up without opening the Live session: the first utterance opens it."""
        await STTService.setup(self, setup)
        self._idle_task = self.create_task(self._idle_handler(), name="gemini-idle")

    async def cleanup(self):
        """Stop the idle watcher and close the session."""
        if self._idle_task:
            await self.cancel_task(self._idle_task)
            self._idle_task = None
        await self._stop_waiting()
        await super().cleanup()

    def _build_live_config(self) -> LiveConnectConfig:
        """Pipecat's config, with Gemini's activity detection turned off."""
        config = super()._build_live_config()
        config.realtime_input_config = RealtimeInputConfig(
            automatic_activity_detection=AutomaticActivityDetection(disabled=True)
        )
        return config

    async def _open_session(self):
        """Open the session; after a reconnect in the middle of an utterance, reopen the activity."""
        session = await super()._open_session()
        if self._active and not self._opening:
            await session.send_realtime_input(activity_start={})
        return session

    def _record_stt_audio_usage(self, audio: bytes | bytearray):
        """Usage metrics count only the audio actually sent (see run_stt and _start_activity)."""

    async def run_stt(self, audio: bytes):
        """Send audio during speech and its tail; otherwise keep it in the pre-roll buffer."""
        if self._active:
            STTService._record_stt_audio_usage(self, audio)
            await self._send_audio(audio)
            if not self._speaking:
                self._tail_left -= len(audio)
                if self._tail_left <= 0:
                    await self._end_activity()
        else:
            self._preroll.append(audio)
            self._preroll_bytes += len(audio)
            limit = int(self._preroll_secs * self.sample_rate) * 2
            while self._preroll_bytes > limit and len(self._preroll) > 1:
                self._preroll_bytes -= len(self._preroll.popleft())
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Open an activity when the local VAD hears speech, close it when it stops."""
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self._start_activity()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._speaking = False
            self._last_speech = time.monotonic()
            self._tail_left = int(self._tail_secs * self.sample_rate) * 2
            if self._active and self._tail_left <= 0:
                await self._end_activity()
        # The parent starts the processing metrics on VAD start
        await super().process_frame(frame, direction)

    async def _start_activity(self):
        self._speaking = True
        self._last_speech = time.monotonic()
        if self._active:
            return  # speech resumed during the tail: same activity
        self._active = True
        # A final still missing now comes with this utterance's
        await self._stop_waiting()
        self._interim = None
        self._replaced = ""
        async with self._connection_lock:
            if not self._receive_task:
                self._opening = True
                try:
                    await self._connect()
                except Exception as e:
                    logger.warning(f"{self}: cannot open the Gemini session: {e}")
                    await self.push_error(
                        error_msg=f"Gemini STT connection error: {e}", exception=e
                    )
                    self._speaking = self._active = False
                    return
                finally:
                    self._opening = False
        session = self._session
        if session is None:
            return
        try:
            await session.send_realtime_input(activity_start={})
            if self._preroll:
                preroll = b"".join(self._preroll)
                STTService._record_stt_audio_usage(self, preroll)
                await session.send_realtime_input(
                    audio=Blob(data=preroll, mime_type=f"audio/pcm;rate={self.sample_rate}")
                )
        except Exception as e:
            logger.warning(f"{self}: activity start failed, reconnecting: {e}")
            self._session = None
            await self._request_reconnect()
        finally:
            self._preroll.clear()
            self._preroll_bytes = 0

    async def _send_finalization_signal(self):
        """Not used: the activity ends after the tail (see run_stt)."""

    async def _end_activity(self):
        """End the activity: Gemini then finalizes the utterance's transcript."""
        self._active = False
        if not self._session:
            return
        try:
            await self._session.send_realtime_input(activity_end={})
            await self._stop_waiting()
            self._final_task = self.create_task(self._wait_for_final(), name="gemini-final")
        except Exception as e:
            logger.warning(f"{self}: activity end failed, reconnecting: {e}")
            self._session = None
            await self._request_reconnect()

    async def _stop_waiting(self):
        task, self._final_task = self._final_task, None
        if task and task is not asyncio.current_task():
            await self.cancel_task(task)

    async def _wait_for_final(self):
        """Use the last interim transcript when the final one does not come."""
        await asyncio.sleep(FINAL_WAIT_SECS)
        self._final_task = None
        interim, self._interim = self._interim, None
        if interim is None or not interim.text.strip():
            return
        logger.warning(f"{self}: no final transcript, using the interim one: {interim.text!r}")
        self._replaced = interim.text.strip()
        await super().push_frame(
            TranscriptionFrame(
                self._replaced,
                interim.user_id,
                interim.timestamp,
                interim.language,
                result=interim.result,
                finalized=True,
            )
        )
        await self.stop_processing_metrics()

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Follow the transcripts on their way out (see _wait_for_final)."""
        if isinstance(frame, InterimTranscriptionFrame):
            self._interim = frame
        elif isinstance(frame, TranscriptionFrame):
            await self._stop_waiting()
            self._interim = None
            if self._replaced and frame.text.strip().startswith(self._replaced):
                frame.text = frame.text.strip()[len(self._replaced) :].strip()
            self._replaced = ""
            if not frame.text:
                return
            # The first interim starts the turn, and that interruption empties the queues: a
            # final right behind it (15 ms, 2026-12-22) was dropped and the sentence lost
            frame.interruptible = False
        await super().push_frame(frame, direction)

    async def _receive_handler(self):
        """Pipecat's receive loop, except that a session closed while idle stays closed.

        Gemini aborts sessions left without audio; reopening them at once would keep a session
        (and its quota) busy for nothing. The next utterance reopens it.
        """
        while True:
            try:
                session = self._session
                if session is None:
                    if not self._active:
                        self._receive_task = None
                        return
                    logger.debug(f"{self}: reopening the Gemini session")
                    session = await self._open_session()
                while True:
                    async for message in session.receive():
                        self._check_and_reset_failure_counter()
                        await self._handle_server_message(message)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                await self._close_session(e)
                if not self._active:
                    logger.debug(f"{self}: Gemini closed the idle session ({e})")
                    self._receive_task = None
                    return
                self._consecutive_failures += 1
                if self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    await self._call_event_handler("on_connection_error", str(e))
                    await self.push_error(
                        error_msg=f"Max consecutive connection failures reached: {e}",
                        exception=e,
                        force_treat_as_permanent=True,
                    )
                    return
                logger.warning(f"{self}: connection lost, will retry: {e}")
                await self.push_error(error_msg=f"connection error: {e}", exception=e)

    async def _idle_handler(self):
        """Close the Live session after a long silence."""
        while True:
            await asyncio.sleep(10)
            idle = time.monotonic() - self._last_speech
            if self._receive_task and not self._active and idle >= self._idle_disconnect_secs:
                async with self._connection_lock:
                    if not self._active:
                        logger.debug(
                            f"{self}: no speech for {idle:.0f}s, closing the Gemini session"
                        )
                        await self._disconnect()
