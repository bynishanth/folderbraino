#!/usr/bin/env bash
set -euo pipefail

if [ ! -x "backend/.venv/bin/uvicorn" ]; then
  echo "Virtual environment not found. Run ./setup.sh first." >&2
  exit 1
fi

echo "Starting FolderBraino..."
./backend/.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8010 &
BACK_PID=$!

(cd frontend && npm run dev) &
FRONT_PID=$!

cleanup() {
  kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "FolderBraino UI: http://127.0.0.1:5173"
wait
