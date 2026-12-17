"""EverHome self-improvement agent, run on the user's PC every few minutes.

It reads the improvement requests the bot queued (``server/improvements.py``), on the
pipecat pod's data volume, and for each one:

- new request: has Claude Code write it in a git worktree on a branch ``auto/<id>``.
  Claude Code may only read and edit files there (no shell, no web, no MCP). This script
  then checks the change itself: allowed files only, size limit, no forbidden calls,
  new modules listed in the Dockerfile, everything compiles, the bot imports and its
  tools build, tests pass. Only then is the branch pushed and the request marked
  "prete" (the satellites announce it). Nothing is deployed.
- request approved by the user's voice ("validee"): merges the branch into main, tags
  the next version, waits for the image, points Argo CD at it, and watches the new pod.
  If it does not come up healthy, it puts the previous version back and reverts main.

It runs either in the cluster (``AGENT_MODE=cluster``: the ``everhome-agent`` pod, next to
pipecat, with the pipecat data volume, its own clone of the repo, a GitHub deploy key and
a Claude Code token) or on the PC (git through WSL, files through ``kubectl exec``).

Usage: ``python agent.py`` (one pass), ``--loop 30`` (a pass every 30 s, for the pod),
``--dry-run`` (reads and reports, changes nothing).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN_CLUSTER = os.getenv("AGENT_MODE") == "cluster"
REPO = Path(os.getenv("AGENT_REPO_DIR") or HERE.parent.parent)  # pipecat-quickstart
WORK = Path(os.getenv("AGENT_WORK_DIR") or REPO.parent / "auto-update")  # worktrees, logs
# The pi-kube manifest kept in step with the deployed tag (PC only: not in the cluster)
ARGO_MANIFEST = os.getenv(
    "AGENT_ARGO_MANIFEST", "" if IN_CLUSTER else r"D:\remi.butet\EverHome\pi-kube\argocd\pipecat.yaml"
)
# With a data dir (the pod mounts pipecat's volume), the request files are read directly
DATA_DIR = os.getenv("AGENT_DATA_DIR")
# Python with the bot's dependencies for the checks (the pod's image has them)
CHECK_PYTHON = os.getenv("AGENT_CHECK_PYTHON")
REMOTE = os.getenv("AGENT_GIT_REMOTE", "git@github.com:rexbut/pipecat.git")
WSL_DISTRO = "Ubuntu-20.04"
GITHUB_REPO = "rexbut/pipecat"
NAMESPACE, DEPLOYMENT = "pipecat", "pipecat"
REQUESTS = "/data/improvements.json"
AGENT = "/data/improvements_agent.json"

CLAUDE_MAX_TURNS = 60
CLAUDE_TIMEOUT = 30 * 60
MAX_DIFF_LINES = 600
ALLOWED_FILES = re.compile(r"^server/([A-Za-z0-9_]+\.py|tests/[A-Za-z0-9_/]+\.py|Dockerfile)$")
FORBIDDEN = re.compile(
    r"\bsubprocess\b|\bos\.system\b|\bos\.popen\b|shutil\.rmtree|\beval\(|\bexec\(|"
    r"__import__|\bpickle\b|sk-ant-|BEGIN [A-Z ]*PRIVATE KEY"
)
CHECK_DEPS = [
    "pipecat-ai[anthropic,cartesia,deepgram,google,mcp,openai,runner,silero,webrtc]==1.17.*",
    "google-genai",
    "onnx-asr[hub]<1",
    "ptts<1",
    "pyyaml",
    "tzdata",
    "pytest",
]
HEALTH_WAIT = 6 * 60  # seconds for the new pod to be ready
HEALTH_STABLE = 90  # then seconds without a restart

LOG = WORK / "agent.log"
DRY_RUN = False


def log(message: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str], *, input: str | None = None, cwd: Path | None = None, timeout=600,
        check=True) -> str:
    result = subprocess.run(
        cmd, input=input, cwd=cwd, timeout=timeout, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"{cmd[0]} {' '.join(cmd[1:3])}...: {result.stderr.strip()[-800:]}")
    return result.stdout


def wsl_path(path: Path) -> str:
    """A path as git sees it: as is in the cluster, under /mnt in WSL on the PC."""
    if IN_CLUSTER:
        return str(path)
    p = str(path.resolve()).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"


def git(*args: str, cwd: Path = REPO, check=True) -> str:
    """git, in WSL on the PC (where the GitHub SSH key is)."""
    if IN_CLUSTER:
        return run(["git", "-C", str(cwd), *args], check=check)
    return run(["wsl", "-d", WSL_DISTRO, "--", "git", "-C", wsl_path(cwd), *args], check=check)


def ensure_repo():
    """The pod clones the repository at start (its work dir is not kept)."""
    if not (REPO / ".git").exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "-q", REMOTE, str(REPO)], timeout=900)


def kubectl(*args: str, input: str | None = None) -> str:
    return run(["kubectl", *args], input=input)


# ---------------------------------------------------------------------------
# The request files, on the pod's data volume


def read_pod_json(path: str, default):
    if DATA_DIR:
        local = Path(DATA_DIR) / Path(path).name
        return json.loads(local.read_text("utf-8")) if local.exists() else default
    out = kubectl("-n", NAMESPACE, "exec", f"deploy/{DEPLOYMENT}", "--", "sh", "-c",
                  f"cat {path} 2>/dev/null || true")
    return json.loads(out) if out.strip() else default


def write_pod_json(path: str, value):
    text = json.dumps(value, ensure_ascii=False, indent=1)
    if DATA_DIR:
        local = Path(DATA_DIR) / Path(path).name
        tmp = local.with_suffix(".agent.tmp")
        tmp.write_text(text, "utf-8")
        tmp.replace(local)
        return
    kubectl("-n", NAMESPACE, "exec", "-i", f"deploy/{DEPLOYMENT}", "--", "sh", "-c",
            f"cat > {path}.tmp && mv {path}.tmp {path}", input=text)


def set_status(request_id: str, **status):
    """Update this agent's status of a request (the server announces some of them)."""
    if DRY_RUN:
        log(f"[dry-run] {request_id}: {status}")
        return
    agent = read_pod_json(AGENT, {})
    entry = agent.setdefault(request_id, {})
    entry.update(status, maj=datetime.now().isoformat(timespec="seconds"))
    write_pod_json(AGENT, agent)
    log(f"{request_id}: {status}")


# ---------------------------------------------------------------------------
# Writing a request


def claude_exe() -> str:
    if IN_CLUSTER and shutil.which("claude"):
        return shutil.which("claude")
    found = sorted(
        Path(os.environ.get("APPDATA", "/nonexistent"), "Claude", "claude-code").glob("*/*/claude.exe"),
        key=lambda p: p.stat().st_mtime,
    )
    if found:
        return str(found[-1])
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("Claude Code introuvable sur ce PC")
    return exe


PROMPT = """Tu travailles dans une copie de travail du dépôt du bot vocal EverHome (Pipecat), \
branche {branch}. Un utilisateur a demandé à voix haute, au bot, cette amélioration :

« {demande} »

Implémente-la dans `server/`. Règles, vérifiées automatiquement après toi :
- Ne modifie que des fichiers `.py` de `server/`, `server/tests/` pour des tests, et \
`server/Dockerfile` uniquement pour ajouter un nouveau module à la ligne `COPY`.
- Aucune nouvelle dépendance. Aucun secret. Pas de subprocess, os.system, eval, exec, pickle.
- Suis le style existant : un outil est une fonction async documentée (voir \
`satellite_tools.py`, `reminders.py`, `improvements.py`), ajoutée à la liste d'outils \
câblée dans `bot.py` ; les réponses du bot sont lues à voix haute.
- Tu ne peux ni lancer de commande ni déployer : un script vérifiera ensuite la \
compilation, l'import de `bot.py`, la construction des outils et les tests de `server/tests/`.
- Si la demande est impossible, dangereuse, ou trop vague pour être faite sans deviner, \
ne change rien et explique pourquoi.

Termine ta réponse par une seule ligne : `RESUME: ` suivi d'une phrase en français, \
lue à voix haute à l'utilisateur, qui dit ce qui change (ou pourquoi rien ne change)."""


def write_request(request: dict):
    rid = request["id"]
    branch = f"auto/{rid}"
    tree = WORK / rid
    set_status(rid, statut="en_cours", branche=branch)
    git("fetch", "-q", "origin")
    if tree.exists():
        git("worktree", "remove", "--force", wsl_path(tree), check=False)
        shutil.rmtree(tree, ignore_errors=True)
    git("worktree", "add", "-q", "-B", branch, wsl_path(tree), "origin/main")

    out = run(
        [claude_exe(), "-p", PROMPT.format(branch=branch, demande=request["demande"]),
         "--output-format", "json", "--max-turns", str(CLAUDE_MAX_TURNS),
         "--permission-mode", "acceptEdits",
         "--allowedTools", "Read,Edit,Write,Glob,Grep",
         "--disallowedTools", "Bash,WebFetch,WebSearch,NotebookEdit,Agent",
         "--strict-mcp-config"],
        cwd=tree, timeout=CLAUDE_TIMEOUT, check=False,
    )
    try:
        result = json.loads(out)
        text = result.get("result") or ""
        if result.get("is_error"):
            raise RuntimeError(text or "erreur de Claude Code")
    except ValueError:
        raise RuntimeError(f"réponse illisible de Claude Code: {out[-300:]}")
    summary = (re.findall(r"RESUME:\s*(.+)", text) or [text.strip()[-300:]])[-1].strip()
    (WORK / f"{rid}.claude.txt").write_text(text, "utf-8")

    changed = [line[3:].strip() for line in git("status", "--porcelain", cwd=tree).splitlines()]
    if not changed:
        set_status(rid, statut="echec", raison=summary)
        return
    check_change(tree, changed)
    git("add", "-A", cwd=tree)
    title = request["demande"].replace("\n", " ")[:60]
    git("-c", "user.name=EverHome agent", "commit", "-q", "-m",
        f"[AUTO {rid}] {title}\n\n{request['demande']}\n\n"
        "Co-Authored-By: Claude <noreply@anthropic.com>", cwd=tree)
    git("push", "-q", "-f", "origin", branch, cwd=tree)
    set_status(rid, statut="prete", resume=summary,
               commit=git("rev-parse", "HEAD", cwd=tree).strip())


def check_change(tree: Path, changed: list[str]):
    """The safeguards: raise with a spoken reason if the change is not acceptable."""
    for path in changed:
        if not ALLOWED_FILES.match(path):
            raise RuntimeError(f"elle touche un fichier non autorisé, {path}")
    git("add", "-A", "--intent-to-add", cwd=tree)
    diff = git("diff", cwd=tree)
    added = [l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    if len(diff.splitlines()) > MAX_DIFF_LINES:
        raise RuntimeError(f"le changement est trop gros ({len(diff.splitlines())} lignes)")
    for line in added:
        if FORBIDDEN.search(line):
            raise RuntimeError(f"elle contient un appel interdit : {line[1:].strip()[:80]}")
    server = tree / "server"
    dockerfile = (server / "Dockerfile").read_text("utf-8")
    for path in changed:
        name = path.removeprefix("server/")
        if "/" not in name and name.endswith(".py") and name not in dockerfile:
            raise RuntimeError(f"le nouveau module {name} n'est pas copié par le Dockerfile")

    # Compile, import the bot and build its tools, run the tests, in a scratch data dir
    script = r"""
import sys, compileall, importlib
sys.path.insert(0, sys.argv[1])
assert compileall.compile_dir(sys.argv[1], quiet=1, maxlevels=0), "compilation"
bot = importlib.import_module("bot")
from pipecat.adapters.llm.schemas.direct_function import DirectFunctionWrapper
for module in list(sys.modules.values()):
    for name, value in list(vars(module).items()) if getattr(module, "__file__", "") and module.__file__.startswith(sys.argv[1]) else []:
        if name.endswith("_TOOLS") and isinstance(value, list):
            for f in value:
                DirectFunctionWrapper(f).to_function_schema()
bot.system_instruction([], "sat-test")
print("ok")
"""
    with tempfile.TemporaryDirectory() as data:
        env = dict(os.environ, IMPROVEMENTS_FILE=f"{data}/improvements.json",
                   REMINDERS_FILE=f"{data}/reminders.json", SATELLITES_FILE=f"{data}/sat.json",
                   PYTHONUTF8="1")
        if CHECK_PYTHON:
            base = [CHECK_PYTHON]
        else:
            deps = [arg for dep in CHECK_DEPS for arg in ("--with", dep)]
            base = ["uv", "run", "-q", "--no-project", *deps, "python"]
        for cmd in ([*base, "-c", script, str(server)],
                    [*base, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(server / "tests")]
                    if (server / "tests").is_dir() else None):
            if cmd is None:
                continue
            result = subprocess.run(cmd, cwd=server, env=env, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=1200)
            if result.returncode != 0:
                (WORK / "last-check.txt").write_text(result.stdout + result.stderr, "utf-8")
                tail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["?"]
                raise RuntimeError(f"les vérifications ont échoué : {tail[0][:160]}")


# ---------------------------------------------------------------------------
# Deploying an approved request


def current_tag() -> str:
    params = json.loads(kubectl("-n", "argocd", "get", "application", "pipecat", "-o",
                                "jsonpath={.spec.source.helm.parameters}"))
    return next(p["value"] for p in params if p["name"] == "image.tag")


def point_argo_at(tag: str):
    params = json.loads(kubectl("-n", "argocd", "get", "application", "pipecat", "-o",
                                "jsonpath={.spec.source.helm.parameters}"))
    for p in params:
        if p["name"] == "image.tag":
            p["value"] = tag
    patch = {"spec": {"source": {"helm": {"parameters": params}}},
             "operation": {"initiatedBy": {"username": "everhome-agent"}, "sync": {"revision": ""}}}
    kubectl("-n", "argocd", "patch", "application", "pipecat", "--type", "merge",
            "-p", json.dumps(patch))
    # Keep the manifest of the pi-kube folder in step (on the PC; applied by hand otherwise)
    if ARGO_MANIFEST and Path(ARGO_MANIFEST).exists():
        manifest = Path(ARGO_MANIFEST)
        text = manifest.read_text("utf-8")
        text = re.sub(r'(- name: image\.tag\s*\n\s*value: )"[^"]*"', rf'\g<1>"{tag}"', text)
        manifest.write_text(text, "utf-8")


def wait_for_image(tag: str):
    deadline = time.time() + 30 * 60
    while time.time() < deadline:
        with urllib.request.urlopen(
            f"https://api.github.com/repos/{GITHUB_REPO}/actions/runs?per_page=10"
        ) as r:
            runs = [x for x in json.load(r)["workflow_runs"] if x["head_branch"] == f"v{tag}"]
        if runs and runs[0]["status"] == "completed":
            if runs[0]["conclusion"] != "success":
                raise RuntimeError(f"la construction de l'image {tag} a échoué")
            return
        time.sleep(30)
    raise RuntimeError(f"l'image {tag} n'a pas été construite à temps")


def healthy(tag: str) -> bool:
    deadline = time.time() + HEALTH_WAIT
    while time.time() < deadline:
        time.sleep(15)
        pods = json.loads(kubectl("-n", NAMESPACE, "get", "pods", "-l",
                                  f"app.kubernetes.io/name={DEPLOYMENT}", "-o", "json"))["items"]
        for pod in pods:
            image = pod["spec"]["containers"][0]["image"]
            statuses = pod["status"].get("containerStatuses") or [{}]
            if image.endswith(f":{tag}") and statuses[0].get("ready"):
                restarts = statuses[0].get("restartCount", 0)
                time.sleep(HEALTH_STABLE)
                pod = json.loads(kubectl("-n", NAMESPACE, "get", "pod",
                                         pod["metadata"]["name"], "-o", "json"))
                status = pod["status"]["containerStatuses"][0]
                return status.get("ready") and status.get("restartCount", 0) == restarts
    return False


def deploy_request(request: dict, status: dict):
    rid = request["id"]
    tree = WORK / rid
    set_status(rid, statut="deploiement")
    git("fetch", "-q", "origin")
    if not tree.exists():  # the pod restarted since: take the pushed branch back
        git("worktree", "prune")
        git("worktree", "add", "-q", "-B", f"auto/{rid}", wsl_path(tree), f"origin/auto/{rid}")
    git("rebase", "-q", "origin/main", cwd=tree)
    git("push", "-q", "origin", f"HEAD:main", cwd=tree)  # fast-forward only
    git("fetch", "-q", "--tags", "origin")
    tags = [t for t in git("tag", "--list", "v*").split() if re.fullmatch(r"v\d+\.\d+\.\d+", t)]
    major, minor, patch = max(tuple(map(int, t[1:].split("."))) for t in tags)
    tag = f"{major}.{minor}.{patch + 1}"
    git("tag", f"v{tag}", cwd=tree)
    git("push", "-q", "origin", f"v{tag}", cwd=tree)
    previous = current_tag()
    log(f"{rid}: deploying {tag} (previous {previous})")
    wait_for_image(tag)
    point_argo_at(tag)
    if healthy(tag):
        set_status(rid, statut="deployee", version=tag)
        cleanup(rid, keep_branch=False)
        return
    log(f"{rid}: {tag} not healthy, back to {previous}")
    point_argo_at(previous)
    git("revert", "--no-edit", "HEAD", cwd=tree)
    git("push", "-q", "origin", "HEAD:main", cwd=tree)
    set_status(rid, statut="retour_arriere", version=previous,
               raison=f"la version {tag} ne démarrait pas correctement.")


def cleanup(rid: str, keep_branch=True):
    tree = WORK / rid
    git("worktree", "remove", "--force", wsl_path(tree), check=False)
    shutil.rmtree(tree, ignore_errors=True)
    if not keep_branch:
        git("push", "-q", "origin", "--delete", f"auto/{rid}", check=False)


# ---------------------------------------------------------------------------


def one_pass():
    requests = read_pod_json(REQUESTS, [])
    agent = read_pod_json(AGENT, {})
    for request in requests:
        rid = request["id"]
        status = agent.get(rid, {})
        state, decision = status.get("statut"), request.get("decision")
        try:
            if decision == "refusee" and state == "prete":
                if not DRY_RUN:
                    cleanup(rid, keep_branch=False)
                set_status(rid, statut="refusee")
            elif state is None and decision is None:
                log(f"{rid}: writing « {request['demande']} »")
                if not DRY_RUN:
                    write_request(request)
            elif state == "prete" and decision == "validee":
                log(f"{rid}: approved, deploying")
                if not DRY_RUN:
                    deploy_request(request, status)
        except Exception as e:
            log(f"{rid}: failed: {e}")
            set_status(rid, statut="retour_arriere" if state == "deploiement" else "echec",
                       raison=str(e)[:300])
            if state != "deploiement":
                cleanup(rid, keep_branch=False)


def main():
    global DRY_RUN
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="read and report only")
    parser.add_argument("--loop", type=int, metavar="SECONDS", help="a pass every SECONDS")
    args = parser.parse_args()
    DRY_RUN = args.dry_run
    WORK.mkdir(parents=True, exist_ok=True)
    if IN_CLUSTER:
        ensure_repo()
    if args.loop:
        log(f"agent started, a pass every {args.loop} s")
        while True:
            try:
                one_pass()
            except Exception as e:  # e.g. the pod being redeployed: try again later
                log(f"pass failed: {e}")
            time.sleep(args.loop)
    lock = WORK / "agent.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - lock.stat().st_mtime < 3 * 3600:
            return  # another pass is running
        lock.unlink()
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        one_pass()
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
