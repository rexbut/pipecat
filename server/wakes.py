"""Every wake of the satellite, kept to retrain the wake word on real false wakes.

At each « Hey Claude » the satellite sends the last 2 s of microphone sound with its
wake event (``"pcm"``: 16 kHz mono 16-bit, base64). Each wake is saved in
``reveils/`` on the data volume as a WAV and a JSON file, with what followed:

- the transcriptions heard in the next WAKE_FOLLOW_S seconds (none: nothing was said
  to it, a false wake is likely);
- ``etiquette``: "faux" when the user says it woke up for nothing
  (``signaler_faux_reveil``), "pas_pour_moi" when the bot went back to standby because
  what it heard was not addressed to it (``arreter_ecoute``).

A sorting script on the training PC fetches them and makes the negatives and positives
of the next training. Only the last WAKES_KEEP wakes are kept (voice recordings).
"""

import base64
import json
import os
import time
import wave
from datetime import datetime
from pathlib import Path

from loguru import logger

WAKE_FOLLOW_S = 20.0
# a wake this long before the reported one, in which nobody spoke, is false too
PREVIOUS_SILENT_S = 60.0
WAKES_KEEP = int(os.getenv("SATELLITE_WAKES_KEEP") or 1500)


def _default_dir() -> Path:
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        return data / "reveils"
    return Path(__file__).parent / "memory" / "reveils"


WAKES_DIR = Path(os.getenv("SATELLITE_WAKES_DIR") or _default_dir())


class WakeLog:
    """The wakes of one satellite session: saves them and notes what followed."""

    def __init__(self, satellite_id: str, folder: Path = WAKES_DIR):
        self.satellite_id = satellite_id
        self.folder = folder
        self._current: Path | None = None  # JSON file of the last wake
        self._at = 0.0
        self._previous: tuple[Path, float] | None = None

    def _recent(self) -> Path | None:
        if self._current and time.monotonic() - self._at < WAKE_FOLLOW_S:
            return self._current
        return None

    def _update(self, path: Path, change):
        try:
            info = json.loads(path.read_text("utf-8"))
            change(info)
            path.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
        except (OSError, ValueError) as e:
            logger.warning(f"Wake file {path.name} not updated: {e}")

    def on_wake(self, event: dict, voice: int = -1, accepted: bool = True):
        """Save the wake's sound and figures; the following transcriptions go with it."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = self.folder / f"{stamp}_{self.satellite_id}_p{event.get('p', 0):.2f}"
        info = {
            "heure": datetime.now().isoformat(timespec="seconds"),
            "satellite": self.satellite_id,
            "p": event.get("p"),
            "seuil": event.get("seuil"),
            "fond_db": event.get("fond"),
            "voix": voice,  # 32 ms windows with a voice in the sound, -1 = not looked at
            "accepte": accepted,  # False: nobody spoke, the satellite went back to sleep
            "transcriptions": [],
            "etiquette": None,
        }
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            pcm = base64.b64decode(event["pcm"]) if event.get("pcm") else b""
            if pcm:
                with wave.open(str(base) + ".wav", "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(pcm)
            info["son_s"] = round(len(pcm) / 32000, 2)
            json_path = Path(str(base) + ".json")
            json_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
        except (OSError, ValueError) as e:
            logger.warning(f"Wake not saved: {e}")
            return
        if self._current:
            self._previous = (self._current, self._at)
        self._current, self._at = json_path, time.monotonic()
        self._prune()

    def on_transcription(self, text: str):
        """Note a transcription heard shortly after the last wake."""
        path = self._recent()
        if path and text.strip():
            self._update(path, lambda i: i["transcriptions"].append(text.strip()))

    def mark(self, label: str) -> bool:
        """Label the last wake (if recent); False when there is none to label."""
        path = self._recent()
        if not path:
            return False
        self._update(path, lambda i: i.update(etiquette=label))
        logger.info(f"Wake {path.stem} labelled {label}")
        return True

    def mark_false(self) -> bool:
        """Label as "faux" the wake the user reports as a false one.

        The user reports it while the false wake is still listening (« tu t'es déclenché
        pour rien », with no « Hey Claude »): the last wake is the false one. A wake just
        before it in which nobody spoke is a false one too (two in a row).
        """
        if self._previous and time.monotonic() - self._previous[1] < PREVIOUS_SILENT_S:
            try:
                said = json.loads(self._previous[0].read_text("utf-8")).get("transcriptions")
            except (OSError, ValueError):
                said = None
            if said == []:
                self._update(self._previous[0], lambda i: i.update(etiquette="faux"))
                logger.info(f"Wake {self._previous[0].stem} labelled faux (silent, just before)")
        return self.mark("faux")

    def _prune(self):
        files = sorted(self.folder.glob("*.json"))
        for old in files[:-WAKES_KEEP]:
            old.unlink(missing_ok=True)
            old.with_suffix(".wav").unlink(missing_ok=True)
