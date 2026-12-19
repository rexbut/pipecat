"""One-time Google consent for the satellite's Google Calendar and Gmail tools (read-only mail).

Opens your browser on Google's consent page, receives the answer on this PC
(http://127.0.0.1:8765/), trades it for a refresh token, and stores the client id,
client secret and refresh token straight into the Kubernetes Secret the bot reads
(pipecat/google-satellite). Nothing secret is printed.

Usage (from this folder, with the OAuth client JSON downloaded from Google Cloud):

    uv run python consent.py client_secret_XXXX.json
    uv run python consent.py client_secret_PRO.json --compte pro

« --compte pro » : un deuxième compte Google, pour sa boîte Gmail seulement (lecture). Ses
identifiants vont dans le Secret pipecat/google-satellite-pro (GOOGLE_PRO_*). Sans option :
compte principal, agenda + Gmail, Secret pipecat/google-satellite (GOOGLE_*).

The client must be a "Desktop app" client (or a "Web application" client with
http://127.0.0.1:8765/ in its authorized redirect URIs), created with
"Use this client for an AI-powered agent", in a project where the Google Calendar API
and the Calendar MCP API are enabled, plus the Gmail API and the Gmail MCP API
(gmail.googleapis.com, gmailmcp.googleapis.com).
"""

import argparse
import base64
import hashlib
import json
import secrets
import subprocess
import sys
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = 8765
REDIRECT = f"http://127.0.0.1:{PORT}/"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
CALENDAR_SCOPES = [
    "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
    "https://www.googleapis.com/auth/calendar.events.freebusy",
    "https://www.googleapis.com/auth/calendar.events.readonly",
    "https://www.googleapis.com/auth/calendar.events",
]
# Gmail en lecture seule : savoir si des e-mails importants sont arrivés, rien envoyer ni effacer
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
NAMESPACE = "pipecat"


def load_client(path: str) -> tuple[str, str]:
    data = json.loads(open(path, encoding="utf-8").read())
    client = data.get("installed") or data.get("web")
    if not client:
        sys.exit("Fichier client OAuth inattendu : ni « installed » ni « web ».")
    if "web" in data and REDIRECT not in client.get("redirect_uris", []):
        sys.exit(f"Client « Application Web » : ajoute {REDIRECT} à ses URI de redirection autorisés.")
    return client["client_id"], client["client_secret"]


def wait_for_code(state: str) -> str:
    result = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if query.get("state", [""])[0] != state:
                self.send_response(400)
                self.end_headers()
                return
            result["code"] = query.get("code", [""])[0]
            result["error"] = query.get("error", [""])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            message = "C'est bon, tu peux fermer cet onglet." if result["code"] else "Autorisation refusée."
            self.wfile.write(f"<p>{message}</p>".encode())

    server = HTTPServer(("127.0.0.1", PORT), Handler)
    while "code" not in result:
        server.handle_request()
    server.server_close()
    if not result["code"]:
        sys.exit(f"Google a refusé l'autorisation : {result['error']}")
    return result["code"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("client_json")
    ap.add_argument("--compte", choices=["principal", "pro"], default="principal")
    args = ap.parse_args()
    if args.compte == "pro":
        scopes, secret, prefix = GMAIL_SCOPES, "google-satellite-pro", "GOOGLE_PRO"
    else:
        scopes, secret, prefix = CALENDAR_SCOPES + GMAIL_SCOPES, "google-satellite", "GOOGLE"
    client_id, client_secret = load_client(args.client_json)
    state = secrets.token_urlsafe(16)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "scope": " ".join(scopes),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    print("Ouverture de la page d'autorisation Google dans ton navigateur...")
    webbrowser.open(url)
    code = wait_for_code(state)

    body = urllib.parse.urlencode({
        "grant_type": "authorization_code",
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": REDIRECT,
        "code_verifier": verifier,
    }).encode()
    with urllib.request.urlopen(urllib.request.Request(TOKEN_URL, data=body)) as response:
        tokens = json.loads(response.read())
    refresh = tokens.get("refresh_token")
    if not refresh:
        sys.exit("Google n'a pas renvoyé de jeton de renouvellement : relance le script.")
    granted = set(tokens.get("scope", "").split())
    missing = [scope.rsplit("/", 1)[1] for scope in scopes if scope not in granted]
    if missing:
        print("Attention, autorisations non accordées :", ", ".join(missing))

    def b64(value: str) -> str:
        return base64.b64encode(value.encode()).decode()

    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": secret, "namespace": NAMESPACE},
        "type": "Opaque",
        "data": {
            f"{prefix}_CLIENT_ID": b64(client_id),
            f"{prefix}_CLIENT_SECRET": b64(client_secret),
            f"{prefix}_REFRESH_TOKEN": b64(refresh),
        },
    }
    # Through stdin, so the values never appear on a command line
    subprocess.run(["kubectl", "apply", "-f", "-"], input=json.dumps(manifest), text=True, check=True)
    print(f"Secret {NAMESPACE}/{secret} enregistré. Pris en compte au prochain redémarrage de Pipecat.")


if __name__ == "__main__":
    main()
