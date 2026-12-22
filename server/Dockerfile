# Self-hosted image of the voice bot (linux/amd64 and linux/arm64).
# Runs Pipecat's runner, which serves the SmallWebRTC signaling endpoint (/api/offer),
# the web client (/client) and the bot itself on port 7860.

ARG PYTHON_VERSION=3.14
ARG NODE_VERSION=24

FROM node:${NODE_VERSION}-bookworm-slim AS node

FROM python:${PYTHON_VERSION}-slim-bookworm

# Version of the official MCP memory server, preinstalled so no npx download at runtime
ARG MEMORY_SERVER_VERSION=2.2.2

# uv, and uvx for Python MCP servers started over stdio
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

# Node.js, needed by the MCP memory server (Node >= 24)
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && npm install --global --no-fund --no-audit "@modelcontextprotocol/server-memory@${MEMORY_SERVER_VERSION}" \
    && npm cache clean --force

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1

# Dependencies first, so code changes do not reinstall them
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY bot.py web_search.py mcp_config.py mcp_servers.yaml phonon_tts.py parakeet_stt.py gemini_stt.py \
     satellite_serializer.py satellite_tools.py reminders.py improvements.py date_tools.py wakes.py speaker_check.py speaker_features.py voice_activity.py turn_start.py ha_mqtt.py ./

# Unprivileged user; the memory volume is mounted on /data
RUN useradd --create-home --uid 1000 --user-group pipecat \
    && mkdir -p /data \
    && chown pipecat:pipecat /data
USER pipecat

ENV MEMORY_MCP_COMMAND=mcp-server-memory \
    MEMORY_FILE_PATH=/data/memory.jsonl

EXPOSE 7860

ENTRYPOINT ["python", "bot.py"]
CMD ["--host", "0.0.0.0", "--port", "7860"]
