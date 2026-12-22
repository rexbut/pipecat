"""MCP servers of the bot, declared in a YAML file instead of in code.

The file (``MCP_SERVERS_FILE``, default ``mcp_servers.yaml`` next to this module) maps
server names to their settings::

    servers:
      github:
        transport: http            # http (streamable HTTP, default), sse or stdio
        url: https://example.com/mcp
        headers:
          Authorization: Bearer ${GITHUB_TOKEN}
        tools: [search_issues]     # optional allow-list, default: every tool
        timeout: 5                 # seconds to connect and list tools, default 5
        instructions: >-           # optional, appended to the system prompt
          Use the GitHub tools for questions about my repositories.

Two servers that expose the same tools (e.g. two Gmail accounts) take ``tool_prefix``
(``perso_`` -> ``perso_search_threads``) and an optional ``label`` put in front of each
description, so the model can tell them apart; calls go to the server under the real name.

``voice_check`` lists the tools (regular expressions on their final name, ``true`` for
all of them) that run only when the voice that asked is the owner's (``speaker_check``):
e.g. ``voice_check: ["^(create|update|delete)_"]`` for the writes of a server.

``${VAR}`` and ``${VAR:-default}`` are replaced by environment variables (defaults may
themselves contain ``${OTHER}``); ``${BOT_DIR}`` is the directory of the bot. A server
that references an unset variable without a default is skipped, so a server whose
token is missing simply stays off. ``enabled: false`` turns a server off explicitly.

stdio servers take ``command`` (a full command line), optional ``args``, ``env`` and
``create_parent_dirs`` (files whose directory must exist before the server starts).

An http server can also take ``oauth`` instead of a fixed ``Authorization`` header, for
servers whose access tokens expire (Google's last an hour, while a satellite session stays
open for days). The bot then gets a fresh access token from the refresh token whenever the
current one is about to expire, and puts it on every request::

      google-calendar:
        url: https://calendarmcp.googleapis.com/mcp/v1self
        oauth:
          token_url: https://oauth2.googleapis.com/token
          client_id: ${GOOGLE_CLIENT_ID}
          client_secret: ${GOOGLE_CLIENT_SECRET}
          refresh_token: ${GOOGLE_REFRESH_TOKEN}
"""

import asyncio
import os
import re
import shlex
import sys
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from mcp import StdioServerParameters
from mcp.client.session_group import SseServerParameters, StreamableHttpParameters
from mcp.client.streamable_http import streamable_http_client
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services import mcp_service
from pipecat.services.mcp_service import MCPClient, ServerParameters

from speaker_check import guard, is_protected

BOT_DIR = Path(__file__).resolve().parent
# A slow server delays the start of every conversation: keep this short
DEFAULT_TIMEOUT = 5.0

# Innermost ${VAR} or ${VAR:-default} first, so defaults can contain other references
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^{}]*))?\}")
# Tool names Anthropic accepts
_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


OAUTH_KEYS = ("token_url", "client_id", "client_secret", "refresh_token")
# Renew an access token this long before it expires
TOKEN_MARGIN = 120.0


class OAuthStreamableHttpParameters(StreamableHttpParameters):
    """Streamable HTTP parameters whose bearer token comes from an OAuth refresh token."""

    oauth: dict[str, str]


# Access tokens by (token_url, client_id, refresh_token): token and expiry (epoch seconds)
_tokens: dict[tuple[str, str, str], tuple[str, float]] = {}
_token_locks: dict[tuple[str, str, str], asyncio.Lock] = {}


def _http_family():
    """The httpx module the MCP SDK is built on (its client and Auth must match)."""
    module = sys.modules[streamable_http_client.__module__]
    return getattr(module, "httpx2", None) or module.httpx


async def _access_token(oauth: dict[str, str], http, force: bool = False) -> str:
    """A valid access token, renewed from the refresh token when needed."""
    key = (oauth["token_url"], oauth["client_id"], oauth["refresh_token"])
    lock = _token_locks.setdefault(key, asyncio.Lock())
    async with lock:
        cached = _tokens.get(key)
        if cached and not force and cached[1] - TOKEN_MARGIN > time.time():
            return cached[0]
        async with http.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                oauth["token_url"],
                data={
                    "grant_type": "refresh_token",
                    "client_id": oauth["client_id"],
                    "client_secret": oauth["client_secret"],
                    "refresh_token": oauth["refresh_token"],
                },
            )
        if response.status_code != 200:
            # The body names the OAuth error (e.g. invalid_grant), never a token
            raise RuntimeError(f"OAuth token refresh failed ({response.status_code}): {response.text[:200]}")
        data = response.json()
        _tokens[key] = (data["access_token"], time.time() + float(data.get("expires_in", 3600)))
        return data["access_token"]


def _refreshing_auth(oauth: dict[str, str], http):
    """An httpx Auth that sets a fresh bearer token, and retries once on a 401."""

    class RefreshingAuth(http.Auth):
        async def async_auth_flow(self, request):
            request.headers["Authorization"] = f"Bearer {await _access_token(oauth, http)}"
            response = yield request
            if response.status_code == 401:
                request.headers["Authorization"] = f"Bearer {await _access_token(oauth, http, force=True)}"
                yield request

    return RefreshingAuth()


_plain_transport = mcp_service._streamable_http_transport


@asynccontextmanager
async def _transport(params: StreamableHttpParameters):
    """Pipecat's streamable-HTTP transport, plus OAuth refresh for OAuth parameters."""
    if not isinstance(params, OAuthStreamableHttpParameters):
        async with _plain_transport(params) as streams:
            yield streams
        return
    http = _http_family()
    async with http.AsyncClient(
        headers=params.headers,
        auth=_refreshing_auth(params.oauth, http),
        timeout=http.Timeout(
            mcp_service._timeout_seconds(params.timeout),
            read=mcp_service._timeout_seconds(params.sse_read_timeout),
        ),
        follow_redirects=True,
    ) as client:
        async with streamable_http_client(
            params.url, http_client=client, terminate_on_close=params.terminate_on_close
        ) as streams:
            yield streams


# Pipecat (1.17) builds the HTTP client itself, with fixed headers only: wrap it so that
# OAuth servers get a refreshing Auth. Other servers go through Pipecat's own code.
mcp_service._streamable_http_transport = _transport


@dataclass
class McpServer:
    """One configured MCP server, ready to connect."""

    name: str
    params: ServerParameters
    tools: list[str] | None
    timeout: float
    instructions: str
    tool_prefix: str = ""
    label: str = ""
    voice_check: list[str] = field(default_factory=list)


def _expand(value: Any, missing: set[str]) -> Any:
    """Replace ${VAR} references in every string of a YAML value."""
    if isinstance(value, dict):
        return {key: _expand(item, missing) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item, missing) for item in value]
    if not isinstance(value, str):
        return value

    variables = {"BOT_DIR": str(BOT_DIR), **os.environ}

    def replace(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        if variables.get(name):
            return variables[name]
        if default is None:
            missing.add(name)
            return ""
        return default

    previous = None
    while previous != value:
        previous, value = value, _ENV_REF.sub(replace, value)
    return value


def _server_params(name: str, config: dict) -> ServerParameters | None:
    transport = config.get("transport", "http")
    if transport in ("http", "sse"):
        if not config.get("url"):
            logger.warning(f"MCP {name}: skipped, no url")
            return None
        headers = {key: str(value) for key, value in (config.get("headers") or {}).items()}
        oauth = config.get("oauth")
        if oauth:
            missing = [key for key in OAUTH_KEYS if not oauth.get(key)]
            if transport != "http" or missing:
                logger.warning(f"MCP {name}: skipped, oauth needs transport http and {', '.join(OAUTH_KEYS)}")
                return None
            return OAuthStreamableHttpParameters(
                url=config["url"], headers=headers or None, oauth={key: str(oauth[key]) for key in OAUTH_KEYS}
            )
        cls = StreamableHttpParameters if transport == "http" else SseServerParameters
        return cls(url=config["url"], headers=headers or None)
    if transport == "stdio":
        if not config.get("command"):
            logger.warning(f"MCP {name}: skipped, no command")
            return None
        for file in config.get("create_parent_dirs") or []:
            Path(file).parent.mkdir(parents=True, exist_ok=True)
        command, *args = shlex.split(config["command"])
        env = {key: str(value) for key, value in (config.get("env") or {}).items()}
        return StdioServerParameters(
            command=command,
            args=[*args, *(str(arg) for arg in config.get("args") or [])],
            env=env or None,
            cwd=config.get("cwd"),
        )
    logger.warning(f"MCP {name}: skipped, unknown transport {transport!r}")
    return None


def load_servers(path: str | Path | None = None) -> list[McpServer]:
    """Read the MCP servers file and return the servers that can be started."""
    path = Path(path or os.getenv("MCP_SERVERS_FILE") or BOT_DIR / "mcp_servers.yaml")
    if not path.exists():
        logger.warning(f"MCP servers file {path} not found: no MCP tools")
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    servers = []
    for name, config in (data.get("servers") or {}).items():
        if not config or config.get("enabled", True) is False:
            continue
        missing: set[str] = set()
        config = _expand(config, missing)
        if missing:
            logger.warning(f"MCP {name}: skipped, missing {', '.join(sorted(missing))}")
            continue
        params = _server_params(name, config)
        if params is None:
            continue
        servers.append(
            McpServer(
                name=name,
                params=params,
                tools=config.get("tools") or None,
                timeout=float(config.get("timeout") or DEFAULT_TIMEOUT),
                instructions=(config.get("instructions") or "").strip(),
                tool_prefix=str(config.get("tool_prefix") or ""),
                label=str(config.get("label") or ""),
                voice_check=_voice_patterns(name, config.get("voice_check")),
            )
        )
    return servers


async def connect(server: McpServer) -> list[FunctionSchema]:
    """Connect to one server and return its tools; empty if it fails or is too slow.

    A failing server never stops the bot: the session starts with the tools it could get.
    """
    client = MCPClient(server_params=server.params, tools_filter=server.tools)
    try:
        tools = await asyncio.wait_for(client.tools(), timeout=server.timeout)
    except TimeoutError:
        logger.error(f"MCP {server.name}: no answer within {server.timeout:g}s, skipped")
        with suppress(Exception):
            await client.close()
        return []
    except Exception as e:
        logger.error(f"MCP {server.name}: unavailable ({e}), skipped")
        with suppress(Exception):
            await client.close()
        return []
    schemas = list(tools.standard_tools)
    if server.tool_prefix:
        schemas = [_prefixed(tool, client, server) for tool in schemas]
    checked = []
    for i, tool in enumerate(schemas):
        if tool.handler and is_protected(tool.name, server.voice_check):
            # FunctionSchema is read-only: a new schema carries the guarded handler
            schemas[i] = FunctionSchema(
                name=tool.name,
                description=tool.description,
                properties=tool.properties,
                required=tool.required,
                handler=guard(tool.name, tool.handler),
            )
            checked.append(tool.name)
    names = [tool.name for tool in schemas]
    logger.info(f"MCP {server.name}: {len(names)} tools ({', '.join(names)})")
    if checked:
        logger.info(f"MCP {server.name}: voice checked: {', '.join(checked)}")
    return schemas


def _voice_patterns(name: str, value: Any) -> list[str]:
    """``voice_check`` as a list of valid regular expressions (``true``: every tool)."""
    if value is True:
        return [".*"]
    patterns = [value] if isinstance(value, str) else list(value or [])
    valid = []
    for p in patterns:
        try:
            re.compile(str(p))
            valid.append(str(p))
        except re.error:
            logger.error(f"MCP {name}: voice_check pattern {p!r} invalid, every tool checked")
            return [".*"]
    return valid


def _prefixed(tool: FunctionSchema, client: MCPClient, server: McpServer) -> FunctionSchema:
    """The same tool under ``tool_prefix + name``; the call still uses the server's real name."""
    original = tool.name

    async def handler(params):
        # Pipecat 1.17: _call_tool runs the MCP call on the client's persistent session
        await client._call_tool(original, params.arguments, params.result_callback)

    label = f"[{server.label}] " if server.label else ""
    return FunctionSchema(
        name=f"{server.tool_prefix}{original}"[:64],
        description=label + (tool.description or ""),
        properties=tool.properties,
        required=tool.required,
        handler=handler,
    )


async def load_tools(
    servers: list[McpServer],
) -> tuple[list[FunctionSchema], list[McpServer]]:
    """Connect to every server in parallel.

    Returns the tools, without duplicate or invalid names, and the servers that answered.
    """
    results = await asyncio.gather(*(connect(server) for server in servers))
    tools: list[FunctionSchema] = []
    seen: set[str] = set()
    connected = []
    for server, server_tools in zip(servers, results, strict=True):
        added = 0
        for tool in server_tools:
            if not _TOOL_NAME.match(tool.name):
                logger.warning(f"MCP {server.name}: tool {tool.name!r} skipped, invalid name")
            elif tool.name in seen:
                logger.warning(f"MCP {server.name}: tool {tool.name!r} skipped, already defined")
            else:
                seen.add(tool.name)
                tools.append(tool)
                added += 1
        if added:
            connected.append(server)
    return tools, connected
