"""WebSocket protocol of the EverHome ESP32 satellites.

The satellites connect to the runner's plain WebSocket route, ``/ws-client``.
Binary messages carry raw audio in both directions: 16-bit little-endian mono PCM
at 16 kHz. The only text message is the one the server sends when the user talks
over the bot, ``{"action": "clear"}``: the satellite then drops the audio it has
not played yet.
"""

import json

from pipecat.frames.frames import AudioRawFrame, Frame, InputAudioRawFrame, InterruptionFrame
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

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Bot audio as raw PCM; an interruption as the clear command."""
        if isinstance(frame, InterruptionFrame):
            await self._reset_audio_out()
            return json.dumps({"action": "clear"})
        if isinstance(frame, AudioRawFrame):
            return await self._resample_audio_out(frame) or None
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Microphone audio from the satellite; it sends no text messages."""
        if not isinstance(data, bytes):
            return None
        audio = await self._resample_audio_in(data)
        if not audio:
            return None
        return InputAudioRawFrame(audio=audio, num_channels=1, sample_rate=self._sample_rate)
