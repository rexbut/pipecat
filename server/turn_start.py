"""When does the user take the floor from the satellite? On words, and not on the bot's own.

The satellite's microphones stay open while it speaks, so that it can be interrupted. What
is left of its own voice then reaches the transcription, which sometimes makes a word or two
of it: the bot used to cut itself short. ``SatelliteTurnStart`` starts a turn:

- on the first recognised word when the bot is silent;
- while it speaks and ``ECHO_S`` after, on ``min_words`` words that are not what it is saying
  (one is enough for « stop », « arrête »...), and said by the owner's voice: the echo is
  sometimes transcribed as a sentence nobody said (« Comment vas-tu ? » during a recipe,
  2026-12-22). Someone else can still interrupt with a stop word;
- while it speaks, as soon as the owner's voice is recognised, before any text: words said
  over the bot come out wrong or not at all, so the sooner it is quiet the better (« Tu
  connais l'entreprise Dropcontact ? » over the weather was lost, 2026-12-22).

``SpokenText``, between the LLM and the TTS, remembers what the bot is saying.
"""

import asyncio
import os
import re
import time
import unicodedata
from collections import deque
from difflib import SequenceMatcher

from loguru import logger
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy

from speaker_check import VoiceCheck

ECHO_S = 1.5  # the echo's transcript can arrive this long after the bot stops
REMEMBER_S = 60.0
VAD_DELAY_S = 0.5  # the voice detection reports speech this long after it began
PLAY_LAG_S = 0.6  # the satellite finishes speaking this long after the server
# Similarity with the owner's voice needed to interrupt, 0 = no check. Measured 2026-12-22 on
# 1.5 to 2.5 s: the bot's voice, clean or cut up, 0.10 at most; the owner over an echo 10 dB
# lower 0.24 at least on 2.5 s, 81 % above 0.20 on 1.5 s
OWNER_SCORE = float(os.getenv("INTERRUPT_VOICE_SCORE") or 0.20)
# Same, on the voice alone, looked at over the last VOICE_WINDOW_S; 0 = wait for the words.
# Measured on 0.7 to 1 s: the bot's voice 0.14 at most, the owner 0.43 at least, and 78 to
# 85 % above 0.25 over an echo 10 dB lower
VOICE_ONLY_SCORE = float(os.getenv("INTERRUPT_VOICE_ONLY_SCORE") or 0.25)
VOICE_WINDOW_S = 1.5
VOICE_EVERY_S = 0.2
TEXT_WINDOW_S = 2.5
# said alone, these are enough to interrupt
STOP_WORDS = {"stop", "arrete", "attends", "attend", "chut", "silence", "jarvis"}


def words(text: str) -> list[str]:
    """Lower-case words without accents."""
    flat = unicodedata.normalize("NFD", text.lower())
    return re.findall(r"[a-z0-9]+", "".join(c for c in flat if unicodedata.category(c) != "Mn"))


class SpokenText(FrameProcessor):
    """Remembers the text sent to the TTS in the last minute."""

    def __init__(self):
        super().__init__()
        self._pieces: deque[tuple[float, str]] = deque()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Note what will be spoken; pass every frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, (LLMTextFrame, TTSSpeakFrame)):
            self.add(frame.text)
        await self.push_frame(frame, direction)

    def add(self, text: str):
        now = time.monotonic()
        self._pieces.append((now, text))
        while self._pieces and now - self._pieces[0][0] > REMEMBER_S:
            self._pieces.popleft()

    def new_words(self, text: str) -> list[str]:
        """The words of ``text`` that the bot has not just said (or something close)."""
        said = set(words("".join(p for _, p in self._pieces)))

        def heard_from_bot(word: str) -> bool:
            return word in said or (
                len(word) > 3 and any(SequenceMatcher(None, word, s).ratio() >= 0.75 for s in said)
            )

        return [w for w in words(text) if not heard_from_bot(w)]


class SatelliteTurnStart(MinWordsUserTurnStartStrategy):
    """Turn start on words; while the bot speaks, on words that are not its own."""

    def __init__(
        self,
        spoken: SpokenText,
        *,
        voice: VoiceCheck | None = None,
        min_words: int = 2,
        **kwargs,
    ):
        super().__init__(min_words=min_words, **kwargs)
        self._spoken = spoken
        self._voice = voice
        self._stopped_at = 0.0
        self._speech_from = 0.0
        self._in_turn = False
        self._voice_task: asyncio.Task | None = None

    async def process_frame(self, frame: Frame):
        """Note when the current speech began; the parent does the rest."""
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._speech_from = time.monotonic() - VAD_DELAY_S
            if self._voice and VOICE_ONLY_SCORE > 0 and self._bot_speaking and not self._voice_task:
                self._voice_task = self.create_task(self._listen_for_owner(), "owner-voice")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._stop_listening_for_owner()
        return await super().process_frame(frame)

    async def cleanup(self):
        """Stop listening for the owner's voice."""
        await self._stop_listening_for_owner()
        await super().cleanup()

    async def handle_user_turn_started(self):
        """The user has the floor: what is heard is no longer filtered."""
        await super().handle_user_turn_started()
        self._in_turn = True

    async def handle_user_turn_stopped(self):
        """The user's turn is over."""
        await super().handle_user_turn_stopped()
        self._in_turn = False

    async def _stop_listening_for_owner(self):
        task, self._voice_task = self._voice_task, None
        if task and task is not asyncio.current_task():
            await self.cancel_task(task)

    async def _listen_for_owner(self):
        """While the bot and someone speak together: start the turn if it is the owner."""
        while self._bot_speaking and not self._in_turn:
            start = max(self._speech_from, time.monotonic() - VOICE_WINDOW_S)
            score, secs = await self._voice.score_since(start)
            if score is not None and score >= VOICE_ONLY_SCORE:
                if self._bot_speaking and not self._in_turn:
                    logger.info(
                        f"While speaking, owner's voice: {score:.2f} on {secs:.1f}s -> interrupted"
                    )
                    await self.report_user_turn_started()
                break
            await asyncio.sleep(VOICE_EVERY_S)
        self._voice_task = None

    async def _is_owner(self, text: str) -> bool:
        """Is this speech, begun while the bot spoke, the owner's and not the bot's echo?"""
        if self._voice is None or OWNER_SCORE <= 0:
            return True
        if not self._bot_speaking and self._speech_from > self._stopped_at + PLAY_LAG_S:
            return True  # begun after the bot's last sound: no echo
        score, secs = await self._voice.score_since(self._speech_from)
        if score is None:  # a pause restarted the speech: too little sound since then
            score, secs = await self._voice.score_since(time.monotonic() - TEXT_WINDOW_S)
        ok = score is not None and score >= OWNER_SCORE
        said = "no score" if score is None else f"{score:.2f}"
        logger.info(f"While speaking, voice of {text!r}: {said} on {secs:.1f}s -> {'owner' if ok else 'not the owner'}")
        return ok

    async def _handle_bot_stopped_speaking(self, frame: BotStoppedSpeakingFrame):
        await super()._handle_bot_stopped_speaking(frame)
        self._stopped_at = time.monotonic()

    async def _handle_transcription(self, frame: TranscriptionFrame | InterimTranscriptionFrame):
        # once the turn is started, everything heard belongs to it
        if self._in_turn or not (
            self._bot_speaking or time.monotonic() - self._stopped_at < ECHO_S
        ):
            await super()._handle_transcription(frame)
            return
        new = self._spoken.new_words(frame.text)
        # one new word is enough once the bot is silent, but none means it heard itself
        needed = self._min_words if self._bot_speaking else 1
        # « j'aime » is one word: a letter before an apostrophe does not count
        starts = bool(STOP_WORDS & set(new)) or (
            sum(len(w) > 1 for w in new) >= needed and await self._is_owner(frame.text)
        )
        if self._in_turn:
            return  # his voice started the turn meanwhile: keep the words
        if not starts and isinstance(frame, InterimTranscriptionFrame):
            logger.debug(f"While speaking, interim {frame.text!r}: new words {new}")
        else:
            logger.info(f"While speaking, heard {frame.text!r}: new words {new} -> {'interrupted' if starts else 'ignored'}")
        if starts:
            await self.report_user_turn_started()
        else:
            await self.trigger_reset_aggregation()
