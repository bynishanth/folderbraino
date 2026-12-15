#!/usr/bin/env bash
set -euo pipefail

echo "=== FolderBraino Setup ==="

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: python3 (3.11+) is required." >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "Error: Node.js / npm (20+) is required." >&2
  exit 1
fi

if [ ! -d "backend/.venv" ]; then
  echo "Creating virtual environment in backend/.venv..."
  "$PYTHON_BIN" -m venv backend/.venv
fi

echo "Installing backend dependencies..."
./backend/.venv/bin/python -m pip install --upgrade pip
./backend/.venv/bin/python -m pip install -r backend/requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo "Installing frontend dependencies..."
(cd frontend && npm install)

echo ""
echo "Setup complete! Next steps:"
echo "  1. (For Local Mode) Pull a local Ollama chat model (FastEmbed embeddings are built-in):"
echo "       ollama pull qwen2.5:1.5b   # Fast CPU mode (or qwen2.5:3b)"
echo "  2. Start FolderBraino:"
echo "       ./start.sh"
