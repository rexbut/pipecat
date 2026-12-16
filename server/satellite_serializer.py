"""WebSocket protocol of the EverHome ESP32 satellites.

The satellites connect to the runner's plain WebSocket route, ``/ws-client``.
Binary messages carry raw audio in both directions: 16-bit little-endian mono PCM
at 16 kHz.

Text messages are JSON:

- server to satellite: ``{"action": "clear"}`` when the user talks over the bot (the
  satellite drops the audio it has not played yet), and the commands of
  ``satellite_tools``, which carry a ``satellite`` key, such as
  ``{"satellite": "volume", "niveau": 6}``;
- satellite to server: ``{"volume": 6}``, its volume from 0 to 10, when it connects
  and whenever it changes; ``{"event": "stop"}`` when a touch key is pressed while
  an alarm or reminder rings (see ``satellite_tools.SatelliteEvents``).
"""

import json

from loguru import logger
from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

SATELLITE_SAMPLE_RATE = 16000


class SatelliteFrameSerializer(FrameSerializer):
    """Raw PCM over WebSocket, as the EverHome satellite firmware speaks it."""

    def __init__(self):
        """Fix the wire rate at 16 kHz both ways; the base class resamples to and from it."""
        super().__init__(
            FrameSerializer.InputParams(
                audio_in_sample_rate=SATELLITE_SAMPLE_RATE,
                audio_out_sample_rate=SATELLITE_SAMPLE_RATE,
            )
        )
        self.volume: int | None = None  # 0 to 10, as the satellite last reported it

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Bot audio as raw PCM; an interruption and satellite commands as JSON text."""
        if isinstance(frame, InterruptionFrame):
            await self._reset_audio_out()
            return json.dumps({"action": "clear"})
        if isinstance(frame, AudioRawFrame):
            return await self._resample_audio_out(frame) or None
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            if isinstance(frame.message, dict) and "satellite" in frame.message:
                return json.dumps(frame.message)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Microphone audio as an input frame; the satellite's reports update its state."""
        if isinstance(data, str):
            try:
                report = json.loads(data)
            except json.JSONDecodeError:
                logger.warning(f"Satellite sent text that is not JSON: {data[:80]!r}")
                return None
            if not isinstance(report, dict):
                return None
            if isinstance(report.get("volume"), int):
                self.volume = report["volume"]
            if "event" in report:
                return InputTransportMessageFrame(message=report)
            return None
        audio = await self._resample_audio_in(data)
        if not audio:
            return None
        return InputAudioRawFrame(audio=audio, num_channels=1, sample_rate=self._sample_rate)
