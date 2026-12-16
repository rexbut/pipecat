"""What the bot can do on the EverHome satellite it is talking through.

The satellite reports its volume (0 to 10) to the serializer; the bot changes it with
the ``regler_volume`` tool, which sends ``{"satellite": "volume", "niveau": N}``.
"""

from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import Frame, InputTransportMessageFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from satellite_serializer import SatelliteFrameSerializer

VOLUME_MAX = 10

SATELLITE_INSTRUCTION = (
    " Tu parles en ce moment à travers un satellite EverHome : une petite enceinte de la "
    "maison, avec des micros, un anneau de lumières et deux touches de volume. Quand on te "
    "demande de parler plus fort ou moins fort, ou de changer le volume, utilise l'outil "
    "regler_volume (de 0 à 10), puis confirme en quelques mots."
)


class SatelliteEvents(FrameProcessor):
    """Acts on the satellite's events, right after the transport input.

    ``{"event": "stop"}``, sent when a touch key is pressed while an alarm or a
    reminder rings, interrupts the bot: the ringtone and the message stop.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Interrupt on a stop event; pass every other frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, InputTransportMessageFrame) and isinstance(frame.message, dict):
            if frame.message.get("event") == "stop":
                logger.info("Satellite: stop pressed, interrupting the bot")
                await self.broadcast_interruption()
            return
        await self.push_frame(frame, direction)


class SatelliteControl:
    """The satellite of one session, as its tools see it.

    Passed to the tools as the worker's ``app_resources``.
    """

    def __init__(
        self,
        serializer: SatelliteFrameSerializer,
        send: Callable[[dict], Awaitable[None]],
    ):
        """Keep the session's serializer (last reported volume) and a way to message the satellite.

        Args:
            serializer: The serializer of the satellite's connection.
            send: Coroutine that sends a JSON message to the satellite.
        """
        self._serializer = serializer
        self._send = send

    @property
    def volume(self) -> int | None:
        """The satellite's volume (0 to 10), as it last reported it; None before its report."""
        return self._serializer.volume

    async def set_volume(self, level: int):
        """Set the satellite's volume (0 to 10)."""
        await self._send({"satellite": "volume", "niveau": level})
        self._serializer.volume = level


async def regler_volume(
    params: FunctionCallParams, niveau: int | None = None, ecart: int | None = None
):
    """Donne ou règle le volume du haut-parleur du satellite par lequel tu parles.

    Sans argument, donne seulement le volume actuel.

    Args:
        niveau: Volume voulu, de 0 (presque muet) à 10 (maximum).
        ecart: Changement relatif du volume actuel, par exemple 2 pour « plus fort »,
            -2 pour « moins fort », 1 pour « un peu plus fort ».
    """
    control: SatelliteControl = params.app_resources
    current = control.volume
    if niveau is None and ecart is None:
        await params.result_callback({"volume": current, "maximum": VOLUME_MAX})
        return
    if niveau is None:
        niveau = (current if current is not None else VOLUME_MAX // 2) + ecart
    target = max(0, min(VOLUME_MAX, round(niveau)))
    await control.set_volume(target)
    logger.info(f"Satellite volume: {current} -> {target}")
    await params.result_callback(
        {"ancien_volume": current, "nouveau_volume": target, "maximum": VOLUME_MAX}
    )
