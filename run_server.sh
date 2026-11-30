#!/bin/bash
# stdio launcher for agent configs (Claude Code/Desktop, Codex, hep-genesis ...).
# Runs from the repo root with this server's own environment (.venv, created by `uv sync`).
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "No .venv here - run: uv sync" >&2
  exit 1
fi
exec .venv/bin/python -m mcp_server "$@"
