"""When does the user take the floor from the satellite? On words, and not on the bot's own.

The satellite's microphones stay open while it speaks, so that it can be interrupted. What
is left of its own voice then reaches the transcription, which sometimes makes a word or two
of it: the bot used to cut itself short. ``SatelliteTurnStart`` starts a turn:

- on the first recognised word when the bot is silent;
- while it speaks and ``ECHO_S`` after, on ``min_words`` words that are not what it is saying
  (one is enough for « stop », « arrête »...).

``SpokenText``, between the LLM and the TTS, remembers what the bot is saying.
"""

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
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy

ECHO_S = 1.5  # the echo's transcript can arrive this long after the bot stops
REMEMBER_S = 60.0
# said alone, these are enough to interrupt
STOP_WORDS = {"stop", "arrete", "attends", "attend", "chut", "silence", "claude"}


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

    def __init__(self, spoken: SpokenText, *, min_words: int = 2, **kwargs):
        super().__init__(min_words=min_words, **kwargs)
        self._spoken = spoken
        self._stopped_at = 0.0

    async def _handle_bot_stopped_speaking(self, frame: BotStoppedSpeakingFrame):
        await super()._handle_bot_stopped_speaking(frame)
        self._stopped_at = time.monotonic()

    async def _handle_transcription(self, frame: TranscriptionFrame | InterimTranscriptionFrame):
        if not (self._bot_speaking or time.monotonic() - self._stopped_at < ECHO_S):
            await super()._handle_transcription(frame)
            return
        new = self._spoken.new_words(frame.text)
        # one new word is enough once the bot is silent, but none means it heard itself
        needed = self._min_words if self._bot_speaking else 1
        # « j'aime » is one word: a letter before an apostrophe does not count
        starts = sum(len(w) > 1 for w in new) >= needed or bool(STOP_WORDS & set(new))
        if not starts and isinstance(frame, InterimTranscriptionFrame):
            logger.debug(f"While speaking, interim {frame.text!r}: new words {new}")
        else:
            logger.info(f"While speaking, heard {frame.text!r}: new words {new} -> {'interrupted' if starts else 'ignored'}")
        if starts:
            await self.report_user_turn_started()
        else:
            await self.trigger_reset_aggregation()
