#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

trap 'kill 0 2>/dev/null || true' EXIT

(
  cd backend
  exec uvicorn backend.app.main:app --host 127.0.0.1 --port 8765
) &

(
  cd frontend
  exec npm run dev -- --host 127.0.0.1 --port 5177
) &

wait