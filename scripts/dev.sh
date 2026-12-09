#!/usr/bin/env bash
# 一键启动后端 + 前端（Git Bash / WSL）
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -x ".venv/Scripts/python.exe" ] && [ ! -x ".venv/bin/python" ]; then
  echo "未找到 .venv，请先执行 uv sync"
  exit 1
fi

PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=".venv/bin/python"

echo "后端：http://127.0.0.1:8000"
PYTHONIOENCODING=utf-8 "$PY" -m uvicorn app.api.server:app --host 127.0.0.1 --port 8000 --reload &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "前端：http://localhost:5173"
cd frontend
npm run dev
