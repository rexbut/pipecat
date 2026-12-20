"""The satellites in Home Assistant, through MQTT discovery.

Each connected satellite appears in Home Assistant as a device with:

- ``notify.<name>_annonce``: the text sent to it is said by the satellite (e.g. from an
  automation: « l'impression est terminée »);
- ``number.<name>_volume``: its volume, 0 to 10, read and set;
- ``event.<name>_mot_de_reveil``: fired at each wake word (``hey_claude``), with its
  probability.

The bot connects to the broker only when ``MQTT_PASSWORD`` is set (Secret created by
hand), as ``MQTT_USERNAME`` (default ``everhome``) on ``MQTT_HOST``:``MQTT_PORT``. Topics:
``homeassistant/<component>/everhome_<id>/<object>/config`` for discovery, and
``everhome/<id>/...`` for states and commands. A satellite that disconnects becomes
unavailable; the bridge's own availability (``everhome/bridge/disponible``) is its
last will, so every satellite turns unavailable if the bot dies.
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger

DISCOVERY_PREFIX = "homeassistant"
BASE = "everhome"
BRIDGE_AVAILABILITY = f"{BASE}/bridge/disponible"
RETRY_S = 10
VOLUME_POLL_S = 2


@dataclass
class _Satellite:
    satellite_id: str
    say: Callable[[str], Awaitable[None]]
    set_volume: Callable[[int], Awaitable[None]]
    get_volume: Callable[[], int | None]
    published_volume: int | None = field(default=None)


_satellites: dict[str, _Satellite] = {}
_client = None  # aiomqtt.Client while connected
_task: asyncio.Task | None = None


def _enabled() -> bool:
    return bool(os.getenv("MQTT_PASSWORD"))


def _device(sid: str) -> dict:
    return {
        "identifiers": [f"everhome_{sid}"],
        "name": f"Satellite {sid}",
        "manufacturer": "EverHome",
        "model": "Satellite XVF3800",
    }


def _discovery(sid: str) -> list[tuple[str, dict]]:
    """(topic, config) of each entity of a satellite."""
    common = {
        "device": _device(sid),
        "availability": [
            {"topic": BRIDGE_AVAILABILITY},
            {"topic": f"{BASE}/{sid}/disponible"},
        ],
        "availability_mode": "all",
    }
    node = f"everhome_{sid}"
    return [
        (
            f"{DISCOVERY_PREFIX}/notify/{node}/annonce/config",
            {
                **common,
                "name": "Annonce",
                "unique_id": f"{node}_annonce",
                "command_topic": f"{BASE}/{sid}/annonce",
                "icon": "mdi:account-voice",
            },
        ),
        (
            f"{DISCOVERY_PREFIX}/number/{node}/volume/config",
            {
                **common,
                "name": "Volume",
                "unique_id": f"{node}_volume",
                "command_topic": f"{BASE}/{sid}/volume/set",
                "state_topic": f"{BASE}/{sid}/volume",
                "min": 0,
                "max": 10,
                "step": 1,
                "mode": "slider",
                "icon": "mdi:volume-high",
            },
        ),
        (
            f"{DISCOVERY_PREFIX}/event/{node}/reveil/config",
            {
                **common,
                "name": "Mot de réveil",
                "unique_id": f"{node}_reveil",
                "state_topic": f"{BASE}/{sid}/reveil",
                "event_types": ["hey_claude"],
                "icon": "mdi:microphone-message",
            },
        ),
    ]


async def _publish(topic: str, payload, retain: bool = False):
    client = _client
    if client is None:
        return
    if not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False)
    try:
        await client.publish(topic, payload, qos=1, retain=retain)
    except Exception as e:  # the connection loop reconnects
        logger.warning(f"MQTT: publish to {topic} failed ({e})")


async def _announce(sat: _Satellite):
    for topic, config in _discovery(sat.satellite_id):
        await _publish(topic, config, retain=True)
    await _publish(f"{BASE}/{sat.satellite_id}/disponible", "online", retain=True)
    sat.published_volume = None  # republished by the volume poll


async def _on_message(topic: str, payload: str):
    if topic == f"{DISCOVERY_PREFIX}/status":
        if payload == "online":  # Home Assistant restarted: discovery again
            for sat in list(_satellites.values()):
                await _announce(sat)
        return
    parts = topic.split("/")
    if len(parts) < 3 or parts[0] != BASE:
        return
    sat = _satellites.get(parts[1])
    if sat is None:
        return
    if parts[2] == "annonce":
        text = payload.strip()
        if text:
            logger.info(f"MQTT: announcement on {sat.satellite_id}: {text!r}")
            await sat.say(text)
    elif parts[2:] == ["volume", "set"]:
        try:
            level = max(0, min(10, round(float(payload))))
        except ValueError:
            return
        logger.info(f"MQTT: volume of {sat.satellite_id} set to {level}")
        await sat.set_volume(level)


async def _poll_volumes():
    while True:
        await asyncio.sleep(VOLUME_POLL_S)
        for sat in list(_satellites.values()):
            volume = sat.get_volume()
            if volume is not None and volume != sat.published_volume:
                sat.published_volume = volume
                await _publish(f"{BASE}/{sat.satellite_id}/volume", str(volume), retain=True)


async def _run():
    global _client
    import aiomqtt

    host = os.getenv("MQTT_HOST") or "mqtt-mosquitto.mqtt.svc.cluster.local"
    port = int(os.getenv("MQTT_PORT") or 1883)
    user = os.getenv("MQTT_USERNAME") or "everhome"
    while True:
        try:
            async with aiomqtt.Client(
                hostname=host,
                port=port,
                username=user,
                password=os.getenv("MQTT_PASSWORD"),
                identifier="everhome-pipecat",
                will=aiomqtt.Will(BRIDGE_AVAILABILITY, "offline", qos=1, retain=True),
            ) as client:
                _client = client
                logger.info(f"MQTT: connected to {host}:{port} as {user}")
                await client.subscribe(f"{BASE}/+/annonce")
                await client.subscribe(f"{BASE}/+/volume/set")
                await client.subscribe(f"{DISCOVERY_PREFIX}/status")
                await _publish(BRIDGE_AVAILABILITY, "online", retain=True)
                for sat in list(_satellites.values()):
                    await _announce(sat)
                poll = asyncio.create_task(_poll_volumes())
                try:
                    async for message in client.messages:
                        payload = message.payload
                        if isinstance(payload, (bytes, bytearray)):
                            payload = payload.decode("utf-8", "replace")
                        await _on_message(str(message.topic), str(payload))
                finally:
                    poll.cancel()
        except Exception as e:
            logger.warning(f"MQTT: {e}; retrying in {RETRY_S} s")
        finally:
            _client = None
        await asyncio.sleep(RETRY_S)


def register(
    satellite_id: str,
    say: Callable[[str], Awaitable[None]],
    set_volume: Callable[[int], Awaitable[None]],
    get_volume: Callable[[], int | None],
) -> Callable[[], None]:
    """Show a connected satellite in Home Assistant; returns the function that hides it."""
    global _task
    if not _enabled():
        return lambda: None
    sat = _Satellite(satellite_id, say, set_volume, get_volume)
    _satellites[satellite_id] = sat
    if _task is None or _task.done():
        _task = asyncio.create_task(_run())
    else:
        asyncio.create_task(_announce(sat))

    def unregister():
        if _satellites.get(satellite_id) is sat:
            del _satellites[satellite_id]
            asyncio.create_task(_publish(f"{BASE}/{satellite_id}/disponible", "offline", retain=True))

    return unregister


def publish_wake(satellite_id: str, probability: float | None):
    """Fire the satellite's wake word event in Home Assistant."""
    if satellite_id in _satellites:
        payload = {"event_type": "hey_claude", "probabilite": probability}
        asyncio.create_task(_publish(f"{BASE}/{satellite_id}/reveil", payload))
