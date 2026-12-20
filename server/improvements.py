"""Self-improvement requests: the bot asks for a change to itself, the user approves it.

The flow, with its safeguards:

1. On a satellite, the user asks for an improvement; ``demander_amelioration`` queues it.
2. An agent on the user's PC (``ops/auto_update/agent.py``) picks it up, has Claude Code
   write it on a branch, checks it (allowed files only, size limit, compile, imports,
   tests) and pushes the branch. Nothing is deployed.
3. When it is ready, a satellite announces it with its summary. The user approves it
   by voice (``valider_amelioration``) or turns it down (``refuser_amelioration``).
4. Only an approved change is merged, tagged and deployed by the agent, which watches
   the new pod and goes back to the previous version if it does not come up.

Two JSON files on the data volume, one writer each: ``improvements.json`` (this server:
the requests and the user's decisions) and ``improvements_agent.json`` (the agent: where
each request stands). The server announces the agent's progress on the satellites
through the reminders (a reminder due now).
"""

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

import reminders
from speaker_check import voice_allows


def _data_dir() -> Path:
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        return data
    return Path(__file__).parent / "memory"


REQUESTS_FILE = Path(os.getenv("IMPROVEMENTS_FILE") or _data_dir() / "improvements.json")
AGENT_FILE = REQUESTS_FILE.with_name("improvements_agent.json")
WATCH_EVERY = 30  # seconds

# What the agent's states mean, as the bot says them
STATES = {
    None: "en attente : l'agent du PC ne l'a pas encore prise",
    "en_cours": "en cours d'écriture par l'agent",
    "prete": "prête et vérifiée, elle attend ta validation",
    "echec": "abandonnée par l'agent",
    "deploiement": "validée, en cours de déploiement",
    "deployee": "déployée",
    "retour_arriere": "déploiement raté, l'ancienne version a été remise",
}
# States announced on the satellites when the agent reaches them
ANNOUNCED = ("prete", "echec", "deployee", "retour_arriere")


def _read(path: Path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return default
    except ValueError as e:
        logger.error(f"Improvements file {path} unreadable: {e}")
        return default


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)


def load_requests() -> list[dict]:
    return _read(REQUESTS_FILE, [])


def load_agent() -> dict:
    return _read(AGENT_FILE, {})


def _find(requests: list[dict], request_id: str) -> dict | None:
    request_id = request_id.strip().lower()
    return next((r for r in requests if r["id"] == request_id), None)


def describe(request: dict, agent: dict) -> dict:
    """A request as the bot reports it."""
    status = agent.get(request["id"], {})
    state = status.get("statut")
    out = {"id": request["id"], "demande": request["demande"], "etat": STATES.get(state, state)}
    if request.get("decision"):
        out["ta_decision"] = request["decision"]
    for key in ("resume", "raison", "version"):
        if status.get(key):
            out[key] = status[key]
    return out


def announcement(request: dict, status: dict) -> str:
    """What the satellites say when the agent reaches an announced state."""
    rid = request["id"]
    state = status.get("statut")
    if state == "prete":
        return (
            f"L'amélioration {rid} est prête : {status.get('resume', request['demande'])}. "
            f"Dis « valide l'amélioration {rid} » pour la déployer, ou refuse-la."
        )
    if state == "deployee":
        return f"L'amélioration {rid} est déployée, version {status.get('version', '?')}."
    if state == "retour_arriere":
        return (
            f"Le déploiement de l'amélioration {rid} a échoué : l'ancienne version a été "
            f"remise. {status.get('raison', '')}"
        )
    return f"L'amélioration {rid} a été abandonnée : {status.get('raison', 'raison inconnue')}."


# ---------------------------------------------------------------------------
# Announcements: watch the agent's file, ring the satellites through the reminders

_watcher: asyncio.Task | None = None


def start_watcher():
    """Start announcing the agent's progress (once per server process)."""
    global _watcher
    if _watcher is None or _watcher.done():
        _watcher = asyncio.get_running_loop().create_task(_watch())


def check_announcements():
    """Queue an announcement for each request that reached an announced state."""
    requests = load_requests()
    agent = load_agent()
    changed = False
    for request in requests:
        status = agent.get(request["id"], {})
        state = status.get("statut")
        done = request.setdefault("annonces", [])
        if state in ANNOUNCED and state not in done:
            reminders.store.add(reminders.now(), announcement(request, status), alarm=False)
            done.append(state)
            changed = True
            logger.info(f"Improvement {request['id']}: announcing {state}")
    if changed:
        _write(REQUESTS_FILE, requests)


async def _watch():
    while True:
        await asyncio.sleep(WATCH_EVERY)
        try:
            check_announcements()
        except Exception as e:
            logger.error(f"Improvements watcher: {e}")


# ---------------------------------------------------------------------------
# Tools


async def demander_amelioration(params: FunctionCallParams, demande: str):
    """Demande une amélioration de toi-même (ton code) à l'agent du PC.

    L'agent l'écrit et la vérifie, sans la déployer ; quand elle est prête, un satellite
    l'annonce, et elle n'est déployée qu'après la validation de l'utilisateur.

    Args:
        demande: Ce qu'il faut changer ou ajouter, précis et complet, en français, tel
            que l'utilisateur l'a demandé (le comportement voulu, pas le code).
    """
    requests = load_requests()
    number = max((int(r["id"][1:]) for r in requests), default=0) + 1
    satellite = getattr(params.app_resources, "satellite_id", None)
    request = {
        "id": f"a{number}",
        "demande": demande.strip(),
        "satellite": satellite,
        "cree": datetime.now(reminders.TZ).isoformat(timespec="seconds"),
        "decision": None,
        "annonces": [],
    }
    requests.append(request)
    _write(REQUESTS_FILE, requests)
    logger.info(f"Improvement {request['id']} requested: {request['demande']!r}")
    await params.result_callback({"id": request["id"], "etat": STATES[None]})


async def lister_ameliorations(params: FunctionCallParams):
    """Donne les améliorations demandées et où elles en sont."""
    agent = load_agent()
    items = [describe(r, agent) for r in load_requests()[-10:]]
    await params.result_callback({"ameliorations": items})


async def valider_amelioration(params: FunctionCallParams, id: str):
    """Valide une amélioration prête : l'agent du PC la déploie.

    Seulement quand l'utilisateur te le demande explicitement, pour cette amélioration-là.

    Args:
        id: L'identifiant de l'amélioration, par exemple "a3".
    """
    if not await voice_allows(params, "valider_amelioration"):
        return
    requests = load_requests()
    request = _find(requests, id)
    if request is None:
        await params.result_callback({"erreur": f"aucune amélioration {id}"})
        return
    state = load_agent().get(request["id"], {}).get("statut")
    if state != "prete":
        await params.result_callback(
            {"erreur": "elle n'est pas prête à être déployée", "etat": STATES.get(state, state)}
        )
        return
    request["decision"] = "validee"
    request["decide_le"] = datetime.now(reminders.TZ).isoformat(timespec="seconds")
    _write(REQUESTS_FILE, requests)
    logger.info(f"Improvement {request['id']} approved")
    await params.result_callback({"id": request["id"], "etat": "validée, l'agent va la déployer"})


async def refuser_amelioration(params: FunctionCallParams, id: str):
    """Refuse ou annule une amélioration : elle ne sera pas déployée.

    Args:
        id: L'identifiant de l'amélioration, par exemple "a3".
    """
    requests = load_requests()
    request = _find(requests, id)
    if request is None:
        await params.result_callback({"erreur": f"aucune amélioration {id}"})
        return
    state = load_agent().get(request["id"], {}).get("statut")
    if state in ("deploiement", "deployee"):
        await params.result_callback({"erreur": "elle est déjà déployée ou en cours de déploiement"})
        return
    request["decision"] = "refusee"
    _write(REQUESTS_FILE, requests)
    logger.info(f"Improvement {request['id']} turned down")
    await params.result_callback({"id": request["id"], "etat": "refusée"})


IMPROVEMENT_TOOLS = [
    demander_amelioration,
    lister_ameliorations,
    valider_amelioration,
    refuser_amelioration,
]

IMPROVEMENT_INSTRUCTION = (
    " Tu peux faire évoluer ton propre code : quand on te demande une nouvelle capacité ou "
    "un changement de ton comportement que tes outils ne permettent pas, propose-le, et si "
    "on est d'accord, transmets-le avec demander_amelioration, en décrivant précisément le "
    "comportement voulu. Un agent sur le PC l'écrit et le vérifie ; un satellite annonce "
    "quand elle est prête. Elle n'est déployée qu'avec valider_amelioration, et seulement "
    "si l'utilisateur te dit explicitement de valider cette amélioration-là ; ne valide "
    "jamais de toi-même. lister_ameliorations donne où elles en sont."
)
