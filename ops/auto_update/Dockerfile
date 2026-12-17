# EverHome self-improvement agent (agent.py), for its pod on pi-kube.
# Built on the pipecat image of the same version: the checks of a change (compile,
# import the bot, build its tools, tests) run with exactly the bot's dependencies.
# Adds git and ssh (its clone and the GitHub deploy key), kubectl (Argo CD, pod health)
# and Claude Code, which writes the changes.

ARG PIPECAT_IMAGE=ghcr.io/rexbut/pipecat:latest
FROM ${PIPECAT_IMAGE}

ARG TARGETARCH
ARG KUBECTL_VERSION=v1.34.1
ARG CLAUDE_CODE_VERSION=latest

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git openssh-client curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${TARGETARCH}/kubectl" \
       -o /usr/local/bin/kubectl \
    && chmod +x /usr/local/bin/kubectl \
    && npm install --global --no-fund --no-audit "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
    && npm cache clean --force \
    && uv pip install --python /app/.venv/bin/python pytest

COPY agent.py /agent/agent.py

USER pipecat
ENV AGENT_MODE=cluster \
    AGENT_REPO_DIR=/work/repo \
    AGENT_WORK_DIR=/work/auto-update \
    AGENT_DATA_DIR=/data \
    AGENT_CHECK_PYTHON=/app/.venv/bin/python

ENTRYPOINT ["python", "/agent/agent.py"]
CMD ["--loop", "30"]
