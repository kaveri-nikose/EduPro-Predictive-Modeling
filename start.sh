#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

uvicorn main:app --app-dir api --host 0.0.0.0 --port 8000 &
API_PID=$!

streamlit run app/streamlit_app.py \
  --server.address 0.0.0.0 \
  --server.port "${PORT:-8501}" \
  --server.headless true &
STREAMLIT_PID=$!

cleanup() {
  kill "$API_PID" "$STREAMLIT_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait "$STREAMLIT_PID"
