"""Reminders, alarms and scheduled actions, on the EverHome satellites.

The bot sets them with tools. They are kept in a JSON file (on the data volume in
production), so they survive restarts. A scheduler in the server process checks them
every few seconds; when one is due, every connected satellite plays a ringtone (alarm)
or a chime (reminder) and the bot says the message. A reminder with an ``action`` is
a scheduled task instead: one satellite session has the bot carry it out with its
tools (Home Assistant...) and say what it did. A reminder that falls due while no
satellite is connected rings when one reconnects, up to ``LATE_LIMIT`` late.
"""

import array
import asyncio
import json
import math
import os
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

TZ = ZoneInfo(os.getenv("WEB_SEARCH_TIMEZONE") or "Europe/Paris")
CHECK_EVERY = 5  # seconds
LATE_LIMIT = timedelta(hours=2)

WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]  # fmt: skip


def _default_file() -> Path:
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        return data / "reminders.json"
    return Path(__file__).parent / "memory" / "reminders.json"


REMINDERS_FILE = Path(os.getenv("REMINDERS_FILE") or _default_file())


def now() -> datetime:
    """The current local time of the house."""
    return datetime.now(TZ)


def spoken_time(when: datetime) -> str:
    """A date and time as the bot says it, e.g. "demain jeudi 17 décembre à 7 h 30"."""
    today = now().date()
    day = when.date()
    prefix = {today: "aujourd'hui ", today + timedelta(days=1): "demain "}.get(day, "")
    minutes = f"{when.minute:02d}" if when.minute else ""
    return (
        f"{prefix}{WEEKDAYS[day.weekday()]} {day.day} {MONTHS[day.month - 1]}"
        f" à {when.hour} h {minutes}".rstrip()
    )


@dataclass
class Reminder:
    """One reminder or alarm."""

    id: str
    due: str  # ISO 8601, local time with offset
    message: str
    alarm: bool
    action: str | None = None  # instruction for the bot to carry out, for a scheduled task

    @property
    def due_at(self) -> datetime:
        """The due time as a datetime."""
        return datetime.fromisoformat(self.due)


class ReminderStore:
    """The reminders, kept in a JSON file."""

    def __init__(self, path: Path):
        """Load the reminders of ``path``, if it exists."""
        self._path = path
        self._items: list[Reminder] = []
        if path.exists():
            try:
                self._items = [Reminder(**item) for item in json.loads(path.read_text("utf-8"))]
            except (ValueError, TypeError) as e:
                logger.error(f"Reminders file {path} unreadable ({e}): starting empty")

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(r) for r in self._items], ensure_ascii=False), "utf-8")
        tmp.replace(self._path)

    def all(self) -> list[Reminder]:
        """The reminders still to ring, soonest first."""
        return sorted(self._items, key=lambda r: r.due_at)

    def add(self, when: datetime, message: str, alarm: bool, action: str | None = None) -> Reminder:
        """Add a reminder."""
        reminder = Reminder(uuid.uuid4().hex[:6], when.isoformat(), message, alarm, action)
        self._items.append(reminder)
        self._save()
        return reminder

    def remove(self, reminder_id: str) -> Reminder | None:
        """Remove a reminder by id; None if there is none."""
        for reminder in self._items:
            if reminder.id == reminder_id:
                self._items.remove(reminder)
                self._save()
                return reminder
        return None

    def pop_due(self, at: datetime) -> list[Reminder]:
        """Remove and return the reminders due at ``at``."""
        due = [r for r in self._items if r.due_at <= at]
        if due:
            self._items = [r for r in self._items if r.due_at > at]
            self._save()
        return due


store = ReminderStore(REMINDERS_FILE)

# ---------------------------------------------------------------------------
# Delivery to the connected satellites

Deliver = Callable[[Reminder], Awaitable[None]]
_satellites: set[Deliver] = set()
_scheduler: asyncio.Task | None = None


def register_satellite(deliver: Deliver) -> Callable[[], None]:
    """Make a satellite session ring the reminders; returns the function that stops it."""
    _satellites.add(deliver)
    _ensure_scheduler()
    return lambda: _satellites.discard(deliver)


def _ensure_scheduler():
    global _scheduler
    if _scheduler is None or _scheduler.done():
        _scheduler = asyncio.get_running_loop().create_task(_run_scheduler())


async def _run_scheduler():
    while True:
        await asyncio.sleep(CHECK_EVERY)
        if not _satellites:
            continue  # due reminders wait in the store for a satellite
        for reminder in store.pop_due(now()):
            if now() - reminder.due_at > LATE_LIMIT:
                logger.warning(f"Reminder {reminder.id} dropped, too late: {reminder.message!r}")
                continue
            logger.info(f"Reminder {reminder.id} rings: {reminder.message!r}")
            # A task is carried out once, by one satellite session; a reminder rings on all
            targets = list(_satellites)[:1] if reminder.action else list(_satellites)
            for deliver in targets:
                try:
                    await deliver(reminder)
                except Exception as e:
                    logger.error(f"Reminder {reminder.id} not delivered to a satellite: {e}")


def spoken_message(reminder: Reminder) -> str:
    """What the bot says when the reminder rings."""
    if reminder.alarm:
        if reminder.message.strip().lower() in ("", "réveil", "reveil"):
            return "C'est l'heure de se réveiller !"
        return f"C'est l'heure : {reminder.message}."
    return f"Rappel : {reminder.message}."


def ringtone(alarm: bool, sample_rate: int = 16000) -> bytes:
    """16-bit mono PCM: six rising two-note chimes (alarm, about 6 s) or one (reminder)."""
    notes = [(880, 0.16), (1320, 0.28), (0, 0.5)] * (6 if alarm else 1)
    samples = array.array("h")
    for freq, duration in notes:
        n = int(sample_rate * duration)
        fade = int(sample_rate * 0.01)
        for i in range(n):
            if not freq:
                samples.append(0)
                continue
            env = min(1.0, i / fade, (n - i) / fade)
            samples.append(int(9000 * env * math.sin(2 * math.pi * freq * i / sample_rate)))
    return samples.tobytes()


# ---------------------------------------------------------------------------
# Tools


def _resolve(heure: str | None, date_str: str | None, dans_minutes: int | None) -> datetime:
    current = now()
    if dans_minutes is not None:
        return (current + timedelta(minutes=dans_minutes)).replace(second=0, microsecond=0)
    if not heure:
        raise ValueError("il faut une heure ou un délai en minutes")
    hour, _, minute = heure.replace("h", ":").partition(":")
    clock = (int(hour), int(minute or 0))
    day = date.fromisoformat(date_str) if date_str else current.date()
    when = datetime(day.year, day.month, day.day, *clock, tzinfo=TZ)
    if when <= current and not date_str:
        when += timedelta(days=1)  # "à 7 h" said in the evening means tomorrow
    if when <= current:
        raise ValueError("cette heure est déjà passée")
    return when


async def programmer_rappel(
    params: FunctionCallParams,
    message: str,
    heure: str | None = None,
    date: str | None = None,
    dans_minutes: int | None = None,
    reveil: bool = False,
    action: str | None = None,
):
    """Programme un rappel, un réveil ou une tâche à faire à une heure précise.

    Un rappel ou un réveil sonne sur les satellites de la maison. Une tâche (avec
    ``action``) est exécutée par toi à l'heure dite, avec tes outils, par exemple
    ouvrir les volets ou allumer une lumière.

    Args:
        message: Ce qu'il faudra dire à ce moment-là, court, par exemple
            "sortir les poubelles". Pour un réveil sans motif, "réveil".
        heure: Heure locale "HH:MM" sur 24 h, par exemple "07:30". Sans date, si
            l'heure est déjà passée aujourd'hui, c'est pour demain.
        date: Date "AAAA-MM-JJ", seulement si ce n'est ni aujourd'hui ni demain.
        dans_minutes: Délai en minutes, à la place de l'heure, par exemple 10 pour
            « dans dix minutes ».
        reveil: True pour un réveil qui sonne longuement, False pour un rappel.
        action: Pour une tâche : l'instruction complète à exécuter à l'heure dite, par
            exemple "ouvre les volets du bureau". Sans action, c'est un simple rappel.
    """
    try:
        when = _resolve(heure, date, dans_minutes)
    except ValueError as e:
        await params.result_callback({"erreur": str(e)})
        return
    reminder = store.add(when, message, reveil, action)
    logger.info(
        f"Reminder {reminder.id} set for {reminder.due}: {message!r} "
        f"(alarm={reveil}, action={action!r})"
    )
    await params.result_callback(
        {
            "programme": spoken_time(when),
            "type": _kind(reminder),
            "id": reminder.id,
        }
    )


async def lister_rappels(params: FunctionCallParams):
    """Liste les rappels et réveils programmés, du plus proche au plus lointain."""
    await params.result_callback(
        {
            "rappels": [
                {
                    "id": r.id,
                    "quand": spoken_time(r.due_at),
                    "message": r.message,
                    "type": _kind(r),
                    **({"action": r.action} if r.action else {}),
                }
                for r in store.all()
            ]
        }
    )


async def annuler_rappel(params: FunctionCallParams, id: str):
    """Annule un rappel ou un réveil programmé.

    Args:
        id: L'identifiant du rappel, donné par lister_rappels ou programmer_rappel.
    """
    reminder = store.remove(id)
    if reminder is None:
        await params.result_callback({"erreur": "aucun rappel avec cet identifiant"})
        return
    await params.result_callback(
        {"annule": reminder.message, "quand": spoken_time(reminder.due_at)}
    )


def _kind(reminder: Reminder) -> str:
    return "tâche" if reminder.action else "réveil" if reminder.alarm else "rappel"


def task_instruction(reminder: Reminder) -> str:
    """What the bot is told when a scheduled task falls due."""
    return (
        f"C'est l'heure de la tâche programmée ({spoken_time(reminder.due_at)}) : "
        f"{reminder.action}. Fais-la maintenant avec tes outils, puis dis en une phrase "
        "très courte ce que tu as fait, ou ce qui n'a pas marché."
    )


REMINDER_TOOLS = [programmer_rappel, lister_rappels, annuler_rappel]

REMINDER_INSTRUCTION = (
    " Tu peux programmer des réveils, des rappels et des tâches (une action à faire à "
    "une heure précise, comme ouvrir les volets à 8 h) à une heure ou dans un délai, "
    "les lister et les annuler, avec les outils programmer_rappel, lister_rappels et "
    "annuler_rappel ; réveils et rappels sonnent sur les satellites. Confirme le jour "
    "et l'heure programmés en une phrase courte."
)
