"""What the bot can do on the EverHome satellite it is talking through.

The satellite reports its volume (0 to 10) to the serializer; the bot changes it with
the ``regler_volume`` tool, which sends ``{"satellite": "volume", "niveau": N}``.

Each satellite also has a memory of its own, kept per satellite id (sent as ``?id=`` when
it connects) in ``satellites.json`` on the data volume: the room it stands in and notes
about it. The bot sets them with ``definir_piece`` and ``noter_sur_ce_satellite``.
"""

import asyncio
import base64
import json
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from loguru import logger
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallResultProperties,
    InputTransportMessageFrame,
    LLMMessagesUpdateFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

import ha_mqtt
from satellite_serializer import SatelliteFrameSerializer
from speaker_check import voice_allows
from voice_activity import wake_has_voice
from wakes import WakeLog

VOLUME_MAX = 10


def _default_profiles_file() -> Path:
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        return data / "satellites.json"
    return Path(__file__).parent / "memory" / "satellites.json"


PROFILES_FILE = Path(os.getenv("SATELLITES_FILE") or _default_profiles_file())


def load_profiles() -> dict:
    """Every satellite's memory, by id: {"piece": str | None, "notes": [str]}."""
    if PROFILES_FILE.exists():
        try:
            return json.loads(PROFILES_FILE.read_text("utf-8"))
        except ValueError as e:
            logger.error(f"Satellites file {PROFILES_FILE} unreadable ({e}): starting empty")
    return {}


def save_profiles(profiles: dict):
    """Write every satellite's memory, atomically."""
    PROFILES_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(profiles, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(PROFILES_FILE)


def profile_of(satellite_id: str) -> dict:
    """The memory of one satellite, empty if it has none yet."""
    profile = load_profiles().get(satellite_id) or {}
    return {"piece": profile.get("piece"), "notes": list(profile.get("notes") or [])}


def satellite_instruction(satellite_id: str) -> str:
    """What the bot knows about the satellite it speaks through, for its system prompt."""
    profile = profile_of(satellite_id)
    text = SATELLITE_INSTRUCTION
    if profile["piece"]:
        text += (
            f" Ce satellite est dans la pièce « {profile['piece']} » : quand on te demande "
            "une action sans préciser la pièce (lumière, volets, chauffage...), c'est celle-là."
            " Si on te dit qu'il a changé de pièce, utilise definir_piece."
        )
    else:
        text += (
            " On ne t'a pas encore dit dans quelle pièce est ce satellite : si on te le dit, "
            "enregistre-le avec definir_piece."
        )
    if profile["notes"]:
        listed = " ; ".join(f"{i}. {n}" for i, n in enumerate(profile["notes"], 1))
        text += f" Notes sur ce satellite : {listed}."
    text += (
        " Ce qu'on te demande de retenir sur ce satellite précisément (sa place, comment "
        "se comporter ici), garde-le avec noter_sur_ce_satellite, pas dans la mémoire globale."
    )
    return text


SATELLITE_INSTRUCTION = (
    " Tu parles en ce moment à travers un satellite EverHome : une petite enceinte de la "
    "maison, avec des micros, un anneau de lumières et deux touches de volume. Quand on te "
    "demande de parler plus fort ou moins fort, ou de changer le volume, utilise l'outil "
    "regler_volume (de 0 à 10), puis confirme en quelques mots. Il t'écoute après « Hey "
    "Jarvis » ; quand on te dit d'arrêter de l'écouter (« stop », « arrête de m'écouter », "
    "« c'est bon, merci », « laisse tomber »), ou qu'il s'est réveillé par erreur et que ce "
    "qu'il entend ne t'est pas adressé, appelle arreter_ecoute sans rien dire : ni « d'accord », "
    "ni « je suis en veille » ; toute réponse parlée le ferait écouter de nouveau. Ne prononce "
    "jamais son mot de réveil (« Hey » suivi de ton nom) : dis « le mot de réveil ». Si on te "
    "dit que le satellite s'est réveillé ou déclenché tout seul, pour rien, appelle "
    "signaler_faux_reveil puis dis seulement « C'est noté »."
    " Ce que tu lis est une transcription de la voix, parfois fausse. Si une phrase n'a pas de "
    "sens, est coupée, ou n'est ni une question, ni une demande, ni une suite de la conversation "
    "(« Good morning à tous », « travail travail », « la relation »), n'y réponds pas et ne "
    "devine pas : dis seulement « Je n'ai pas bien compris, tu peux répéter ? ». Si la phrase "
    "suivante n'a pas de sens non plus, appelle arreter_ecoute sans rien dire. Mais si une telle "
    "phrase arrive alors que tu viens d'obtenir un résultat d'outil que tu n'as pas encore "
    "donné, ignore-la et donne la réponse à la question d'avant. Un simple "
    "bonjour ou une réponse courte à ta question sont normaux ; un merci seul termine la "
    "conversation : appelle arreter_ecoute. Quand on te demande "
    "ce qu'est une entreprise, une marque ou une personne, c'est une nouvelle question, sans "
    "lien avec la réponse d'avant : cherche sur internet."
)


# After a refused wake, the bit of noise already sent must not reopen the listening
REFUSED_QUIET_S = 2.0


class SatelliteEvents(FrameProcessor):
    """Acts on the satellite's events, right after the transport input.

    ``{"event": "stop"}``, sent when a touch key is pressed while an alarm or a
    reminder rings, interrupts the bot: the ringtone and the message stop.
    ``{"event": "wake", "p": .., "fond": .., "seuil": .., "pcm": ..}`` is logged at each
    wake word and its sound saved in the wake log. When it carries ``"attend": true`` the
    satellite waits for an answer before it chimes: ``{"satellite": "reveil_ok"}``, or
    ``reveil_non`` when nobody spoke (noise), and it goes back to sleep silently.
    """

    def __init__(self, wake_log: WakeLog | None = None):
        super().__init__()
        self._wake_log = wake_log
        self.turn_open = False  # the user is talking (set by the turn events, bot.py)
        self._refused_at = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Interrupt on a stop event; pass every other frame on."""
        await super().process_frame(frame, direction)
        # The voice detection holds the satellite's listening from the first syllables, and
        # lets go when nobody took the floor (noise): the satellite does not judge by level
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if time.monotonic() - self._refused_at > REFUSED_QUIET_S:
                await self._tell_satellite("ecoute")
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and not self.turn_open:
            await self._tell_satellite("fin_ecoute")
        if isinstance(frame, InputTransportMessageFrame) and isinstance(frame.message, dict):
            event = frame.message.get("event")
            if event == "stop":
                logger.info("Satellite: stop pressed, interrupting the bot")
                await self.broadcast_interruption()
            elif event == "wake":
                # probabilité du mot de réveil et bruit de fond au moment du réveil
                m = frame.message
                logger.info(f"Satellite: wake word (p={m.get('p')}, cutoff={m.get('seuil')}, noise={m.get('fond')} dB)")
                accepted, voice = await self._check_voice(m)
                if self._wake_log:
                    self._wake_log.on_wake(m, voice=voice, accepted=accepted)
                if self._wake_log and accepted:
                    ha_mqtt.publish_wake(self._wake_log.satellite_id, m.get("p"))
            return
        await self.push_frame(frame, direction)

    async def _tell_satellite(self, what: str):
        await self.push_frame(OutputTransportMessageUrgentFrame(message={"satellite": what}))

    async def _check_voice(self, wake: dict) -> tuple[bool, int]:
        """Look for a voice in the wake's sound and answer the satellite if it waits."""
        if not wake.get("attend"):
            return True, -1
        try:
            pcm = base64.b64decode(wake.get("pcm") or "")
        except ValueError:
            pcm = b""
        accepted, voice = await asyncio.to_thread(wake_has_voice, pcm)
        answer = "reveil_ok" if accepted else "reveil_non"
        if not accepted:
            self._refused_at = time.monotonic()
        await self._tell_satellite(answer)
        logger.info(f"Satellite: {voice} windows with a voice -> {answer}")
        return accepted, voice


# Après ce silence, une nouvelle phrase ouvre une nouvelle conversation (contexte vidé) :
# l'assistant ne reste pas sur une consigne d'il y a longtemps (« arrête », mise en veille...).
FRESH_CONVERSATION_S = float(os.getenv("SATELLITE_FRESH_CONVERSATION_S") or 60)


class FreshConversation(FrameProcessor):
    """Between the STT and the user aggregator: empties the conversation when the
    satellite has been quiet for FRESH_CONVERSATION_S (no transcription, bot not speaking).

    A satellite session lasts for days; without this, an old instruction (a « stop » taken
    for itself, a standby) kept steering the next requests. The system prompt and the
    satellite's own memory are untouched.
    """

    def __init__(self, idle_s: float = FRESH_CONVERSATION_S, wake_log: WakeLog | None = None):
        super().__init__()
        self._idle_s = idle_s
        self._wake_log = wake_log
        self._last = time.monotonic()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Clear the context before the first transcription after a long silence."""
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame):
            self._last = time.monotonic()
        elif isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._wake_log:
                self._wake_log.on_transcription(frame.text)
            now = time.monotonic()
            if now - self._last > self._idle_s:
                logger.info(f"Satellite: {now - self._last:.0f}s of silence, new conversation")
                clear = LLMMessagesUpdateFrame(messages=[], run_llm=False)
                clear.interruptible = False  # the turn starting now must not drop it
                await self.push_frame(clear)
            self._last = now
        await self.push_frame(frame, direction)


class SatelliteControl:
    """The satellite of one session, as its tools see it.

    Passed to the tools as the worker's ``app_resources``.
    """

    def __init__(
        self,
        serializer: SatelliteFrameSerializer,
        send: Callable[[dict], Awaitable[None]],
        satellite_id: str = "satellite",
        wake_log: WakeLog | None = None,
        voice=None,
    ):
        """Keep the session's serializer (last reported volume) and a way to message the satellite.

        Args:
            serializer: The serializer of the satellite's connection.
            send: Coroutine that sends a JSON message to the satellite.
            satellite_id: The satellite's id, the key of its memory.
            wake_log: Its wakes, labelled by the tools.
        """
        self._serializer = serializer
        self._send = send
        self.satellite_id = satellite_id
        self.wake_log = wake_log
        self.voice = voice  # speaker_check.VoiceCheck, for sensitive tools

    def update_profile(self, change: Callable[[dict], None]) -> dict:
        """Apply ``change`` to this satellite's memory and save it; returns the new memory."""
        profiles = load_profiles()
        profile = profile_of(self.satellite_id)
        change(profile)
        profiles[self.satellite_id] = profile
        save_profiles(profiles)
        return profile

    @property
    def volume(self) -> int | None:
        """The satellite's volume (0 to 10), as it last reported it; None before its report."""
        return self._serializer.volume

    async def set_volume(self, level: int):
        """Set the satellite's volume (0 to 10)."""
        await self._send({"satellite": "volume", "niveau": level})
        self._serializer.volume = level

    async def stop_listening(self):
        await self._send({"satellite": "veille"})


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


async def definir_piece(params: FunctionCallParams, piece: str):
    """Enregistre la pièce où se trouve le satellite par lequel tu parles.

    Args:
        piece: Le nom de la pièce, tel que la maison le connaît, par exemple "bureau".
    """
    if not await voice_allows(params, "definir_piece"):
        return
    control: SatelliteControl = params.app_resources
    control.update_profile(lambda p: p.update(piece=piece.strip()))
    logger.info(f"Satellite {control.satellite_id}: room set to {piece!r}")
    await params.result_callback({"piece": piece.strip(), "satellite": control.satellite_id})


async def noter_sur_ce_satellite(
    params: FunctionCallParams, note: str | None = None, oublier: int | None = None
):
    """Ajoute ou oublie une note propre au satellite par lequel tu parles.

    Pour ce qui ne concerne que ce satellite, par exemple « tu es sur la table de nuit » ou
    « parle doucement le soir ». Le reste va dans la mémoire globale.

    Args:
        note: La note à retenir, courte.
        oublier: Le numéro de la note à oublier, tel qu'affiché dans tes instructions.
    """
    if not await voice_allows(params, "noter_sur_ce_satellite"):
        return
    control: SatelliteControl = params.app_resources

    def change(profile: dict):
        if oublier is not None and 1 <= oublier <= len(profile["notes"]):
            profile["notes"].pop(oublier - 1)
        if note:
            profile["notes"].append(note.strip())

    profile = control.update_profile(change)
    logger.info(f"Satellite {control.satellite_id}: notes now {profile['notes']}")
    await params.result_callback({"notes": profile["notes"]})


async def arreter_ecoute(params: FunctionCallParams):
    """Remet le satellite en veille : il arrête de t'écouter jusqu'au prochain « Hey Jarvis ».

    À utiliser quand on te demande d'arrêter d'écouter, ou quand le satellite s'est
    réveillé par erreur (ce qu'il entend ne t'est pas adressé).
    """
    control: SatelliteControl = params.app_resources
    await control.stop_listening()
    logger.info(f"Satellite {control.satellite_id}: back to standby")
    if control.wake_log:
        control.wake_log.mark("pas_pour_moi")
    await params.result_callback(
        {"veille": True}, properties=FunctionCallResultProperties(run_llm=False)
    )


async def signaler_faux_reveil(params: FunctionCallParams):
    """Note que le satellite vient de se réveiller pour rien (personne n'a dit le mot de réveil).

    À utiliser quand l'utilisateur dit que le satellite s'est déclenché tout seul, sans
    qu'on l'appelle : ce réveil servira d'exemple négatif au prochain entraînement du mot
    de réveil. Remet aussi le satellite en veille.
    """
    control: SatelliteControl = params.app_resources
    noted = bool(control.wake_log and control.wake_log.mark_false())
    await control.stop_listening()
    await params.result_callback({"note": noted, "veille": True})


SATELLITE_TOOLS = [regler_volume, definir_piece, noter_sur_ce_satellite, arreter_ecoute, signaler_faux_reveil]
