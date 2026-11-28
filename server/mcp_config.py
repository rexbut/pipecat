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

``${VAR}`` and ``${VAR:-default}`` are replaced by environment variables (defaults may
themselves contain ``${OTHER}``); ``${BOT_DIR}`` is the directory of the bot. A server
that references an unset variable without a default is skipped, so a server whose
token is missing simply stays off. ``enabled: false`` turns a server off explicitly.

stdio servers take ``command`` (a full command line), optional ``args``, ``env`` and
``create_parent_dirs`` (files whose directory must exist before the server starts).
"""

import asyncio
import os
import re
import shlex
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from mcp import StdioServerParameters
from mcp.client.session_group import SseServerParameters, StreamableHttpParameters
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.mcp_service import MCPClient, ServerParameters

BOT_DIR = Path(__file__).resolve().parent
# A slow server delays the start of every conversation: keep this short
DEFAULT_TIMEOUT = 5.0

# Innermost ${VAR} or ${VAR:-default} first, so defaults can contain other references
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^{}]*))?\}")
# Tool names Anthropic accepts
_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass
class McpServer:
    """One configured MCP server, ready to connect."""

    name: str
    params: ServerParameters
    tools: list[str] | None
    timeout: float
    instructions: str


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
    names = [tool.name for tool in tools.standard_tools]
    logger.info(f"MCP {server.name}: {len(names)} tools ({', '.join(names)})")
    return list(tools.standard_tools)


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
