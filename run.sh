#!/bin/bash
set -e
cd "$(dirname "$0")"
source venv/bin/activate
echo "Starting FootTrack Analytics at http://localhost:8000"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
