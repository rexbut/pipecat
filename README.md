# pipecat-quickstart

A Pipecat AI voice agent built with a cascade pipeline (STT → LLM → TTS).

## Configuration

- **Bot Type**: Web
- **Transport**: SmallWebRTC (browser, Android and ESP32 clients), plus raw PCM over the
  plain WebSocket route `/ws-client` for the EverHome satellites (`satellite_serializer.py`:
  16-bit mono 16 kHz both ways, `{"action": "clear"}` on interruption)
- **Pipeline**: Cascade
  - **STT**: Gemini 3.5 Transcribe Live, fed only the speech detected by the local VAD (or Parakeet, local)
  - **LLM**: Anthropic Claude (Haiku)
  - **TTS**: Gemini TTS

## Setup

### Server

1. **Navigate to server directory**:

   ```bash
   cd server
   ```

2. **Install dependencies**:

   ```bash
   uv sync
   ```

3. **Configure environment variables**:

   ```bash
   cp .env.example .env
   # Edit .env and add your API keys
   ```

4. **Run the bot**:

   ```bash
   uv run bot.py
   ```

   The runner serves every transport; the caller selects which one (a web/mobile
   client picks its transport when it connects; a telephony provider connects to
   `/ws`).

## Project Structure

```
pipecat-quickstart/
├── server/              # Python bot server
│   ├── bot.py           # Main bot implementation
│   ├── pyproject.toml   # Python dependencies
│   ├── .env.example     # Environment variables template
│   ├── .env             # Your API keys (git-ignored)
│   ├── Dockerfile       # Container image for Pipecat Cloud
│   └── pcc-deploy.toml  # Pipecat Cloud deployment config
├── .gitignore           # Git ignore patterns
└── README.md            # This file
```

## Tools

- **Web search** (`web_search.py`, Anthropic server-side `web_search` tool): news, weather, facts to check
- **Satellite volume** (`satellite_tools.py`, satellite sessions only): the bot knows it speaks
  through an EverHome satellite and reads or sets its speaker volume (0 to 10)
- **Reminders and alarms** (`reminders.py`, satellite sessions only): set, list and cancel them
  at a time or after a delay; kept in `/data/reminders.json` (`REMINDERS_FILE`), they ring on
  every connected satellite (chime or ringtone, then the message spoken)
- **MCP servers**, declared in `server/mcp_servers.yaml` (format at the top of `server/mcp_config.py`),
  read at the start of each conversation:
  - **Home Assistant** (`HA_MCP_URL` + `HA_TOKEN`): device control through the Assist API
  - **Memory** (official MCP memory server, Node >= 24): durable knowledge graph in `memory/memory.jsonl`
  - add any HTTP, SSE or stdio server there, no code change: `${VAR}` references come from `.env`

## Deploying (Docker / Kubernetes)

`server/Dockerfile` builds a self-contained image (Python 3.14, Node 24, memory server preinstalled).
The GitHub Actions workflow publishes it for `linux/arm64` and `linux/amd64` to `ghcr.io/<owner>/<repo>`;
a `v0.1.0` git tag adds the `0.1.0` image tag.

```bash
cd server
docker build -t pipecat-home .
docker run --env-file .env -p 7860:7860 -v pipecat-data:/data pipecat-home
```

On Kubernetes, use the `pipecat` Helm chart (`oci://ghcr.io/rexbut/charts/pipecat`). WebRTC audio
flows over UDP straight to the bot, so the chart runs it with `hostNetwork` by default.

## Building with an AI coding agent

Extending this bot with Claude Code, Codex, or another AI coding assistant? Give it live, accurate Pipecat context instead of stale training data with the **Pipecat Context Hub** — a local index of Pipecat docs, examples, and API source your agent queries over MCP:

```bash
# The Context Hub ships with the CLI
uv tool install "pipecat-ai[cli]"
pipecat context-hub install
```

`install` registers the MCP server with each coding agent it finds and builds the index — a few minutes and about 900 MB the first time. MCP servers load at session start, so do this before opening your coding session, and note the server won't start against an empty index. See the [Pipecat Context Hub docs](https://docs.pipecat.ai/api-reference/context-hub) for the full setup.

## Learn More

- [Pipecat Documentation](https://docs.pipecat.ai/)
- [Pipecat GitHub](https://github.com/pipecat-ai/pipecat)
- [Pipecat Examples](https://github.com/pipecat-ai/pipecat-examples)
- [Discord Community](https://discord.gg/pipecat)