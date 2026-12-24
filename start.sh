#!/bin/sh
# Starts MedCite at http://localhost:8000. Ollama must be running.
cd "$(dirname "$0")" || exit 1
exec uv run uvicorn medcite.api:app --host 127.0.0.1 --port 8000
